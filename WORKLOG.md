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
