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

### [세션 4] SIFT 강의자료 반영, 저장소 공개 범위 결정, 원본 영상 업로드
- **요청**: "SIFT 내용이 있는 강의자료(`Lecture 06 Feature Descriptors.pdf`)를 올렸다. 저장소는 public으로 둔다 (다른 학생이 내 GitHub을 모름). 원본 영상도 GitHub에 올린다."
- **수행**:
  - `brew install poppler` (PDF 렌더링/텍스트 추출 도구) 설치 → 강의자료 100쪽 텍스트 추출해서 읽음.
  - 강의의 SIFT 정의 (85~95쪽):
    - 검출: DoG로 LoG를 근사, 2배씩 다운샘플한 옥타브, 26-이웃 극값 (78쪽)
    - 기술자: (1) **선택된 스케일에서** 키포인트 주변 16×16 윈도우와 edge 방향, (2) 10° bin magnitude 히스토그램(36 bin)에서 피크, (3) 피크를 빼서 방향 회전, (4) 4×4 서브영역마다 45° bin(8 bin) 히스토그램, (5) 128차원으로 합치고 단위 길이로 정규화
    - 매칭: 최소 거리 + Lowe ratio test (95쪽)
    - Harris: Sobel 미분 가능, w는 uniform 또는 Gaussian, R=det−α·tr² (α 0.04~0.06), threshold, NMS (53~58쪽)
  - **AI 오류 1건 발견, 수정 (AI 활용 기록용)**: 세션 3에서 AI가 안내문 문구만 보고 기준선 기술자를 정할 때 "원본 해상도의 16×16 고정 윈도우"와 "Lowe식 방향(원형 영역 + Gaussian 가중)"으로 추정했음. 강의자료를 확인하니 강의 기준선은 "선택된 스케일의 16×16 윈도우"이고, 방향 히스토그램도 같은 16×16 윈도우에서 가중 없이 계산함 → 기준선을 강의에 맞게 수정.
    - `DescriptorConfig.window` 기본값: "fixed" → **"octave"** (키포인트의 옥타브/레이어 Gaussian 영상, 1px 간격)
    - 방향 계산: 16×16 정사각 윈도우의 magnitude 히스토그램을 기본으로 하고, Lowe식은 새 플래그 `orient_lowe`로 분리
    - "fixed" 모드는 비교용으로만 남김
  - 강의와 안내문의 차이: 강의(88쪽)는 "방향을 빼서 회전"만 언급하고, 안내문은 "window turned to that orientation"이라고 명시 → 안내문을 따라 윈도우 샘플링 격자 자체를 회전.
  - `.gitignore`에서 영상 제외 규칙 삭제 (`*.pdf`는 계속 제외: 강의자료와 안내문은 공개 저장소에 올리지 않음) → `dataset1.MOV`, `dataset2.MOV` 커밋.
- **결과: 강의 기준선에서 개선을 하나씩 누적 추가 (예비, frame_001, SIFT 검출 동일, ratio 0.75, 정답 매칭 수 / precision)**

  | 단계 | 1.5× | 2× | 3× | 15° | 30° | 90° |
  |---|---|---|---|---|---|---|
  | 기준선 (강의) | 70 44% | 356 82% | 36 26% | 180 71% | 634 86% | 973 98% |
  | + window=scale | 514 84% | 377 90% | 152 75% | 319 83% | 700 88% | 957 98% |
  | + interp | 516 84% | 375 90% | 153 75% | 319 83% | 715 87% | 955 98% |
  | + orient_lowe | 557 84% | 390 88% | 180 73% | 445 83% | 809 86% | 966 98% |
  | + gauss_weight | 556 83% | 393 88% | 183 70% | 401 84% | 798 86% | 968 98% |
  | + trilinear | 590 84% | 403 89% | 191 80% | 717 87% | 848 85% | 965 98% |
  | + multi_orient | 754 85% | 487 89% | 231 83% | 1085 89% | 1077 87% | 1131 98% |
  | + clip 0.2 | 749 84% | 487 89% | 227 82% | 1115 89% | 1081 87% | 1135 98% |

  - 해석 메모:
    - 기준선은 2×(정확히 옥타브 하나)에서만 좋음. 1.5×와 3×는 옥타브 사이 스케일이라 고정 16px 윈도우가 덮는 실제 영역이 달라짐 → 스케일에 비례한 윈도우가 가장 큰 개선.
    - 15° 회전에는 trilinear(bin 경계 효과)와 multi_orient가 크게 기여.
    - interp, gauss_weight, clip은 거의 효과 없음 → "도움이 안 된 시도" 후보. clip은 조명 변화용이라 합성 쌍에서는 효과가 없을 것으로 예상했던 결과.
    - 기준선에서 15°가 30°보다 낮은 이유는 아직 미확인 (조사 예정).
    - 이 순서는 예비 실험. 최종 E1b는 "실패를 보고 → 개선 하나 추가" 순서로 기록하고 ablation도 추가.
- **다음 단계**: 체이닝, 캔버스, 워핑, 블렌딩 → 첫 파노라마

### [세션 4 계속] 체이닝, 캔버스, 워핑, 블렌딩 구현 → 첫 파노라마
- **수행 (구현)**:
  - `panorama/warp.py`:
    - `chain_homographies()`: 기준 프레임 왼쪽은 H_pairs를 곱하고, 오른쪽은 역행렬을 곱함
    - `compute_canvas()`: 모든 프레임 모서리를 투영한 bbox + translation T. 모서리가 w≤0으로 가면(기준 광축에서 90° 넘음) `valid=False`로 표시하고 캔버스 크기 상한 적용 → E8 대비
    - `warp_inverse()`: bbox 안 캔버스 픽셀마다 H⁻¹로 원본 좌표를 구해 bilinear/nearest 샘플링
    - `warp_forward()`: 원본 픽셀마다 H로 보내고, nearest(겹치면 평균) 또는 bilinear splatting(가중치 정규화)
    - `footprint()`: hole 판정용, 원래 값이 있어야 하는 캔버스 영역 (E5)
    - `area_stretch()`: E8용
  - `panorama/blend.py`: 프레임을 sweep 순서대로 하나씩 합성. 겹침의 행별 중앙에 seam, α가 band 폭에 걸쳐 1→0으로 선형 감소. band=0은 hard seam, "whole"은 강의 7장 36쪽처럼 겹침 전체 α=0.5, "feather"는 겹침 전체에 걸친 선형 감소.
    - 해석 메모: 강의 36쪽 α맵은 겹침 영역이 균일한 회색(0.5)으로 보임 → "whole overlap as in class"를 α=0.5 평균으로 해석하고, 선형 feather도 같이 비교 예정.
  - `panorama/pipeline.py`: 단계마다 함수 하나 (`detect`, `describe`, `match`, `homography`, `chain`, `warp_all`, `blend`), `Config` 데이터클래스, `run_panorama()`.
    - 기본값: SIFT, FINAL_DESC(scale 윈도우 + orient_lowe + trilinear + multi_orient, 예비), ratio 0.75, RANSAC 2000회, τ=3, 재적합 on, 정규화 on, 가운데 기준, inverse+bilinear, band 50.
    - `reference_index("middle")` = (n−1)//2 → 4장이면 frame 1 (src 143).
- **결과: 첫 Set 1 파노라마** (`results/panorama_set1_v0.jpg`, 캔버스 5126×2013, 6.8초)

  | 쌍 | 키포인트 | 매칭 | 인라이어 | 비율 | 필요 반복(p=0.99) |
  |---|---|---|---|---|---|
  | 0-1 | 1524 / 1905 | 573 | 304 | 0.53 | 56 |
  | 1-2 | 1905 / 1831 | 548 | 312 | 0.57 | 42 |
  | 2-3 | 1831 / 1466 | 447 | 216 | 0.48 | 83 |

  - 육안 확인: 차, 간판, 도로선이 자연스럽게 이어짐. 오른쪽 끝(frame 3, 엘리베이터 문)이 크게 늘어남. 기준이 frame 1이라 오른쪽이 기준에서 더 멀기 때문 → E8에서 정량화.
  - 기술자 개선 후 인라이어 비율이 0.33(기준선, 세션 3)에서 0.53으로 오름.
- **다음 단계**: `run.py` CLI와 실험 스크립트(E2~E9), 체크포인트 찍는 도구, E1a/E1b 정식 실험
