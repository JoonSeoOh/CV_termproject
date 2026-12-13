# 작업 로그 (WORKLOG)

> 목적: 사용자와 AI(Claude Code, 모델 Claude Opus 5.5)가 함께 한 모든 작업을 시간순으로 기록한다.
> 나중에 보고서의 **날짜별 실패/수정 로그(dated log)**와 **생성형 AI 활용 기록**으로 한 번에 정리하기 위한 원자료.
> 형식: [날짜 시각] **요청**(사용자가 시킨 것) → **수행**(AI가 한 것) → **결과** → **결정/다음 단계**

---

## 2026-12-13 (토)

### [세션 1] 과제 분석 및 계획 수립
- **요청**: 안내문 PDF(국/영), `extract_frames.py`, `test_pairs.py`, 강의자료 `1. Panorama.pdf`를 첨부하고 "다 읽고 100점 받기 위한 계획을 세워줘". 사용자는 조건에 맞춘 .mov 두 개를 가진 상태.
- **수행**:
  - 첨부 자료 전부 읽음.
  - 작업 폴더/환경 확인.
- **결과 (환경 상태)**:
  - 폴더에 .mov 없음 (당시), Python 3.14.6 존재, **numpy / opencv 미설치**, **ffmpeg 미설치**.
  - 마감 2026-12-16 23:59 → 남은 기간 약 3.5일.
- **AI가 제시한 계획 요지**:
  1. 오늘: 환경 세팅 → `extract_frames.py`로 촬영 검증 (경고 시 재촬영 필수) → git/GitHub
  2. 저장소 구조: 단계별 함수 1개, `run.py --exp eX` 단일 플래그로 실험 재현, 강의 외 기법은 모두 on/off 플래그 (ablation·"제거 시 현상" 대응)
  3. 파이프라인에서 cv2 블러/resize/Sobel도 쓰지 않고 numpy 직접 구현 (허용 범위: I/O, 색변환, 그리기, numpy.linalg). cv2 교차검증은 `verify/`에 격리
  4. 실험별 측정 방법 설계 (E1a~E9). 주요 아이디어:
     - E7: src 프레임 번호가 60의 배수인 프레임은 every 5/15/30/60 모든 세트에 포함 → 기준/마지막 프레임을 공통으로 고정하고 체크포인트로 누적오차 측정
     - E8: 첫 프레임 기준이면 마지막 프레임 바깥 가장자리가 광축에서 약 105° (>90°) → 평면 투영 불가(w'≤0), 캔버스 폭발 예상 → 예측·검증·수식 설명으로 가점
     - E9: 배경/전경 각각 H 추정 → 서로 다른 H 로 시차 설명
  5. 예측은 실험 실행 전에 git 커밋 (예측 선행 증거)
  6. 일정: 12/13 환경+검출/기술자/매칭/DLT, 12/14 RANSAC~블렌딩+E2~E6,E8, 12/15 E1a/E1b/E7/E9, 12/16 보고서+재현성 확인 후 제출
- **결정/다음 단계**: 사용자가 .mov 업로드 후 1단계 진행.

### [세션 2] 데이터 업로드, 로그 파일 생성, 1단계 시작
- **요청**: "조건에 맞춘 .mov 파일을 폴더에 올려놨다. 폴더 안에 우리가 한 로그(뭘 했고, 결과가 어땠고, 내가 뭘 시켰는지)를 모두 저장하는 파일을 만들어라. 나중에 한 번에 다시 정리할 수 있도록."
- **수행**:
  - 폴더 확인: `dataset1.MOV` (33.9 MB, Set 1 회전), `dataset2.MOV` (37.0 MB, Set 2 걷기) 확인.
  - 이 파일(`WORKLOG.md`) 생성.
  - 환경 세팅: `brew install ffmpeg` (ffmpeg 설치됨, /opt/homebrew/bin/ffmpeg), `python3 -m venv .venv`, `pip install numpy opencv-python matplotlib` → numpy 2.5.5 / opencv 5.1.0 / matplotlib 3.11.2.
  - ffprobe로 영상 메타데이터 확인 (보고서 "촬영 설정"에 사용):

    | 파일 | 기종 | iOS | 코덱 | 해상도 | fps | 프레임 수 | 길이 | 회전 태그 |
    |---|---|---|---|---|---|---|---|---|
    | dataset1.MOV | iPhone Air | 27.2.1 | HEVC | 3840×2160 | 30 | 318 | 10.6 s | 없음(가로) |
    | dataset2.MOV | iPhone Air | 27.2.1 | HEVC | 3840×2160 | 30 | 348 | 11.6 s | 없음(가로) |

  - `extract_frames.py` 실행 (HEVC지만 opencv-python으로 바로 열려서 `--ffmpeg` 불필요). 출력은 `data/` 아래:
    - `python extract_frames.py dataset1.MOV -o data/set1_frames`
    - `python extract_frames.py dataset2.MOV --set 2 -o data/set2_frames`
    - `python extract_frames.py dataset1.MOV --every N -o data/set1_everyN` (N = 5, 15, 30, 60; E7용)
- **결과**:
  - **Set 1: 경고 없음 ("The capture is within Section 2.1.")** → 재촬영 불필요
    - sweep 약 74.2° (규정 60–80°), 패닝 속도 median 7.6 / p90 8.64 / max 9.25 °/s (규정 <10°/s)
    - 선명도 median 2740, 선명한 프레임 318/318
    - 세로 흔들림 median |dy| 0.41 px/프레임 (4K 기준)
    - 선택된 프레임 4장 (overlap 0.6): src frame [0, 143, 246, 317] → `frame_000~003.jpg`, 1280×720
  - **Set 2: 경고 없음** → 재촬영 불필요
    - 선명도 median 2622, 348/348 선명
    - 선택된 프레임 3장: src frame [0, 217, 347], 1280×720
  - E7 프레임 수: every5 = 64장, every15 = 22장, every30 = 11장, every60 = 6장 (모두 경고 없음)
    - 참고: src 프레임 0, 60, 120, 180, 240, 300은 4개 세트 모두에 들어감 → E7의 공통 기준/마지막 프레임 후보 (마지막 프레임 317은 every60에 없음 → "마지막"은 src 300으로 통일하는 방안)
  - 장면 육안 확인: 도심 보도. 앞쪽에 검은 승용차, 뒤쪽 간판(PINK AGE, GOARA HAIR CARE, 맥도날드, PC방), 볼록거울, 주황 콘, 엘리베이터 문.
    - Set 2: 차가 1 m 이내, 배경 간판은 멀리 있음 → 시차가 크다 (E9에 적합)
    - Set 1 관찰: 앞쪽 차가 비교적 가까움 → 손으로 회전하면 카메라 중심이 조금 이동해서 차에 작은 시차가 생길 수 있음. 정합 잔차가 남으면 보고서에서 논의할 거리.
- **확인 필요 (사용자에게 질문)**: 촬영할 때 손떨림 보정(Stabilization / Action mode) on/off, AE/AF 잠금 여부 → 보고서 필수 기록 항목
- **다음 단계**: git 저장소 초기화 → 파이프라인 뼈대 (filters, detect, describe, match, homography) 구현

### [세션 3] 촬영 설정 확인, GitHub 연결, 파이프라인 앞부분 구현
- **요청**: "손떨림 보정은 켜져 있었고, 초점 잠금은 잘 했다. 깃 저장소 JoonSeoOh/CV_termproject.git 만들어놨다." (이전 질문 "바로 진행할까요?"에 대한 답 → 진행)
- **촬영 설정 기록 (보고서용)**: iPhone Air, iOS 27.2.1, 1x 메인 렌즈, 4K 30fps, **손떨림 보정 ON**, AE/AF 잠금 ON (iPhone은 길게 누르면 노출과 초점이 같이 잠김)
  - 판단: 보정 ON은 2.1절 위반이 아님 (안내문은 "기록"만 요구) → 재촬영 안 함. 단, 보정은 프레임마다 crop/warp를 넣어서 순수 회전 homography 가정을 약간 깨뜨릴 수 있음 → 정합 잔차의 원인 후보로 보고서에서 논의.
- **수행 (git)**:
  - `gh` CLI 없음. git 전역 설정(JoonSeoOh)과 osxkeychain 자격증명 사용.
  - 원격 저장소는 **public**이고 비어 있었음 (비로그인 HTTP 200으로 확인).
  - `.gitignore`: `.venv`, `__pycache__`, `*.pdf`(과제 안내문은 강의 자료라 공개 저장소에서 제외), `*.MOV`(원본 영상은 업로드 여부를 사용자에게 확인 예정) 제외.
  - `requirements.txt`, `README.md`(초안) 작성 → 첫 커밋 → `origin main`에 push 성공.
- **수행 (구현)**: `panorama/` 패키지
  - `filters.py`: 직접 구현한 Gaussian 커널과 separable 컨볼루션(reflect 패딩), Sobel, 중앙차분, max filter(NMS용), 2배 다운/업샘플(좌표 규약: 다운샘플 결과의 (x,y)가 원본의 (2x,2y)), bilinear/nearest 샘플링. cv2는 imread와 cvtColor에만 사용.
  - `detect.py`: `harris()` (고정 스케일, R=det−k·tr², NMS, 상위 3000개), `build_scale_space()` (σ0=1.6, s=3, 옥타브당 s+3장, 4옥타브), `sift_detect()` (26-이웃 극값 + contrast threshold 0.03). E1b 옵션: `refine`(Taylor 서브픽셀), `edge_r`(edge 제거), `upsample`. 옥타브 좌표 → 원본 좌표 변환은 ×2^o.
  - `describe.py`: `DescriptorConfig` 플래그로 기준선과 개선을 전환. 기준선 = 36-bin 방향 argmax, 16×16 고정 윈도우(원본 해상도 1px 간격), nearest 샘플링, hard binning, L2 정규화. 개선 플래그: `window`(fixed/octave/scale), `interp`, `gauss_weight`, `trilinear`, `multi_orient`, `clip`, `rootsift`.
  - `match.py`: `match_ratio()` (chunk 단위 거리행렬, ratio=None이면 ratio test 끔).
  - `homography.py`: `normalize_points()` (Hartley), `dlt()` (SVD로 최소 특이벡터), `ransac_homography()` (4점 샘플, 공선 퇴화 제거, 인라이어 전체 재적합 옵션, 적응적 반복 옵션, `needed_iterations()`), `project()` (w≤0이면 nan).
- **결과 1: set1 frame_000 ↔ frame_001, 기준선 기술자, ratio 0.75, RANSAC 1000회, τ=3**

  | 검출기 | 키포인트 | 매칭 | 우리 인라이어 | cv2.findHomography 인라이어 (교차검증) |
  |---|---|---|---|---|
  | SIFT | 1262 / 1602 | 182 | 60 (0.33) | 58 |
  | Harris | 757 / 899 | 160 | 83 (0.52) | 79 |

  - 두 H로 프레임 중심을 옮긴 위치의 차이는 0.1~0.4 px. 겹침 밖으로 외삽되는 모서리는 수십 px 차이가 남 (인라이어가 겹침 영역에만 있으니 예상된 결과).
  - 소요 시간: SIFT 검출 0.8 s/2장, 기술자 0.2 s, 매칭 0.01 s, RANSAC 1000회 1.2 s.
  - 관찰: 이 쌍은 겹침이 약 60%인데 기준선의 인라이어 비율이 낮음 (SIFT 0.33) → 기술자 개선 여지.
- **결과 2: test_pairs.py 예비 실험 (frame_001, ratio 0.75, 정답 / 매칭 수 / precision)**. E1b 방향을 잡기 위한 것이고, 최종 E1b 표는 개선을 하나씩 추가하며 다시 만든다.

  | 설정 | 1.5× 축소 | 2× | 3× | 15° 회전 | 30° | 90° |
  |---|---|---|---|---|---|---|
  | Harris + 기준선 | 37/63 59% | 6/32 19% | 0/24 0% | 245/277 88% | 431/448 96% | 574/591 97% |
  | SIFT + 기준선 | 24/105 23% | 1/71 1% | 0/65 0% | 207/263 79% | 608/671 91% | 991/1021 97% |
  | SIFT + octave 윈도우 | 89/179 50% | 380/451 84% | 44/186 24% | 242/315 77% | 736/868 85% | 979/1007 97% |
  | SIFT + 전체 개선(scale 윈도우, interp, gauss, trilinear, multi-orient, clip 0.2) | 749/889 84% | 487/546 89% | 227/276 82% | 1115/1254 89% | 1081/1237 87% | 1135/1157 98% |
  | 위 + refine + edge(r=10) | 438/461 95% | 284/300 95% | 143/172 83% | 690/703 98% | 644/670 96% | 640/649 99% |

  - 해석 메모:
    - 기준선은 축소에 완전히 실패함. 기술자가 원본 해상도의 16px 고정 윈도우라서 검출기가 찾은 스케일을 쓰지 않기 때문 → E1b 첫 개선의 동기.
    - octave 윈도우는 2×(정확히 옥타브 하나)에서만 크게 좋아지고 1.5×와 3×는 약함 → 연속 스케일 윈도우가 필요하다는 근거.
    - refine+edge는 precision을 올리지만 정답 매칭 수는 줄어듦 → "한쪽은 올리고 다른 쪽은 내리는" trade-off 사례.
    - 90°는 기준선도 97%. 90° 회전은 픽셀 격자가 그대로 보존되어 nearest 샘플링 오차가 없기 때문으로 추정. 15°가 30°보다 낮은 점은 원인을 확인해야 함.
- **다음 단계**: 사용자에게 SIFT 강의자료를 요청 ("강의 그대로" 기준선을 정확히 맞추기 위해) → 체이닝, 캔버스, 워핑, 블렌딩 → 첫 파노라마 → 체크포인트 찍는 도구
