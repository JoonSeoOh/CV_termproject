# 스마트폰 동영상으로 만드는 파노라마

컴퓨터비전 텀 프로젝트 (2026-2). 직접 찍은 동영상에서 프레임을 뽑고, 특징점 검출부터 블렌딩까지 각 단계를 NumPy로 구현해서 한 장의 파노라마로 이어 붙인다.

![Set 1 최종 파노라마](results/panorama/panorama_set1.jpg)

## 과제 개요
- **목표**: 수업에서 다룬 파이프라인(검출 → 기술자 → 매칭 → RANSAC 호모그래피 → 워핑 → 블렌딩)을 직접 구현하고, 단계마다 선택지를 바꿔 가며 내 데이터에서 무엇이 왜 더 나은지 실험으로 확인한다.
- **데이터 두 개**
  - Set 1: 제자리에서 카메라를 돌려 찍은 메인 입력.
  - Set 2: 가까운 물체를 두고 옆으로 걸으며 찍은 영상. 시차 때문에 스티칭이 깨지는 것을 보기 위한 것.
- **구현 범위**: 라이브러리는 영상 입출력, 색 변환, 그리기, `numpy.linalg`에만 썼다. 블러, 미분, 리샘플링도 NumPy로 직접 구현했다 (`panorama/filters.py`). OpenCV의 매칭, 호모그래피, 워핑 함수는 교차검증(`--exp verify`)에만 썼다.

## 촬영 환경
| 항목 | 설정 |
|---|---|
| 기종 | iPhone Air (iOS 27.2.1), 메인 1x 렌즈 |
| 영상 | 가로, 4K 3840×2160, 30 fps, HEVC |
| 노출 / 초점 | AE/AF 잠금 |
| 손떨림 보정 | 켜짐 |
| Set 1 (회전) | 제자리 회전, sweep 약 74°, 회전 속도 중앙값 7.6 °/s (최대 9.3 °/s), `extract_frames.py` 경고 없음 → 겹침 60%로 4프레임 |
| Set 2 (시차) | 1 m 이내의 차를 두고 옆으로 2~3 m 이동, 경고 없음 → 3프레임 |

## 파이프라인
```mermaid
flowchart LR
    V[동영상] --> F[프레임 추출<br/>1280×720]
    F --> D[검출<br/>SIFT / Harris]
    D --> S[SIFT 기술자<br/>128차원]
    S --> M[매칭<br/>NN + ratio 0.75]
    M --> H[호모그래피<br/>DLT + RANSAC τ=8]
    H --> C[체이닝<br/>가운데 프레임 기준]
    C --> W[역방향 워핑<br/>bilinear]
    W --> B[α 블렌딩<br/>50 px 띠]
    B --> P[파노라마]
```

| 단계 | 함수 (`panorama/pipeline.py`) | 구현 (`panorama/`) |
|---|---|---|
| 1. 검출 | `detect()` | `detect.py`: `harris()`, `sift_detect()` (가우시안 스케일 공간 4 옥타브, DoG, 26-이웃 극값, 대비 임계값) |
| 2. 기술자 | `describe()` | `describe.py`: `sift_describe()` (36-bin 지배 방향, 회전한 16×16 윈도우, 4×4 셀 × 8 bin, 단위 길이) |
| 3. 매칭 | `match()` | `match.py`: `match_ratio()` (최근접 이웃 + ratio test) |
| 4. 호모그래피 | `homography()` | `homography.py`: `dlt()`, `ransac_homography()` (좌표 정규화, 인라이어 전체 재적합) |
| 5. 체이닝 | `chain()` | `warp.py`: `chain_homographies()`, `compute_canvas()` |
| 6. 워핑 | `warp_all()` | `warp.py`: `warp_inverse()` (bilinear), `warp_forward()` (비교용) |
| 7. 블렌딩 | `blend()` | `blend.py`: `blend_all()` (겹침 중앙의 선형 α 띠) |

전체 실행은 `run_panorama()`, 단계별 선택지는 `Config` 한 곳에 모여 있다.

## 실행 방법
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run.py --panorama      # 최종 파노라마 (Set 1, Set 2) -> results/panorama/
python run.py --exp e3        # 실험 하나 -> results/e3/
python run.py --exp all       # 모든 실험 (약 10분)
```

| 플래그 | 실험 |
|---|---|
| `--exp e1a` | Harris(고정 스케일) vs SIFT 검출기: 인접 프레임, 1.5×/2×/3× 축소본 |
| `--exp e1b` | 강의 그대로의 SIFT 기술자에 개선을 하나씩 추가, 최종 버전에서 하나씩 제거 |
| `--exp e2` | ratio test off / 0.6 / 0.75 / 0.9 |
| `--exp e3` | 4점 모델 vs 인라이어 재적합 × 좌표 정규화 on/off (체크포인트 재투영 오차) |
| `--exp e4` | RANSAC 반복 20/100/500 × τ 1/3/10, 10회 실행 분산 (+ 체크포인트 기준 τ sweep) |
| `--exp e5` | forward vs inverse 워핑, nearest vs bilinear: hole 수 |
| `--exp e6` | 블렌딩 띠 폭 0 / 10 / 50 / 200 px / 전체 겹침 |
| `--exp e7` | 프레임 간격 5 / 15 / 30 / 60: 쌍당 인라이어, 마지막 프레임 누적 오차 |
| `--exp e8` | 기준 프레임 첫 번째 vs 가운데: 면적 늘어남, 캔버스 크기 |
| `--exp e9` | 같은 파이프라인을 Set 2에 적용: 시차로 어디서 어떻게 깨지는가 |
| `--exp verify` | OpenCV와 교차검증 (매칭, 호모그래피, 워핑) |
| `--exp extras` | 강의 밖에서 추가한 처리를 하나씩 껐을 때의 결과 |

모든 난수는 seed를 고정했으므로, 같은 명령으로 같은 수치가 나온다. 각 실험의 통계는 `results/<실험>/*.csv`, `*.json`에 저장되고, 그림은 실행할 때 같은 폴더에 생성된다.

## 저장소 구성
```
run.py                 실행 진입점 (--panorama, --exp)
panorama/              파이프라인: 단계별 함수
experiments/           실험 E1a~E9 (comparison.py), 교차검증과 제거 실험 (checks.py)
tools/                 체크포인트를 손으로 찍는 도구 (mark_checkpoints.py)
extract_frames.py      프레임 추출 (수업 제공)
test_pairs.py          축소/회전 복사본과 정답 매칭 채점 (수업 제공)
data/
  video/               원본 동영상 dataset1.MOV, dataset2.MOV
  set1_frames/         Set 1 프레임 + summary.json
  set2_frames/         Set 2 프레임 + summary.json
  set1_every{5,15,30,60}/  E7용 프레임 간격별 추출 + summary.json
  checkpoints_set1.json    체크포인트 (E3, E4)
  checkpoints_e7.json      체크포인트 (E7: 원본 프레임 300 ↔ 180)
results/
  <실험>/              실험별 통계 (csv, json)
  panorama/            최종 파노라마 Set 1, Set 2
```

프레임은 수업에서 제공한 스크립트로 추출했다.
```bash
python extract_frames.py data/video/dataset1.MOV -o data/set1_frames
python extract_frames.py data/video/dataset2.MOV --set 2 -o data/set2_frames
python extract_frames.py data/video/dataset1.MOV --every 5 -o data/set1_every5   # 15, 30, 60도 같은 방식
```
체크포인트는 `python tools/mark_checkpoints.py set1` (E7은 `e7`)로 프레임 위에서 직접 찍었다. 매칭 결과는 쓰지 않았다.
