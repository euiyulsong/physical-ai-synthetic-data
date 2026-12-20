# Physical AI: World-Model Synthetic Data — Quality & Real-vs-Synthetic Training

SO-100 로봇 pick-and-place 실제 데이터(`lerobot/svla_so100_pickplace`)를 기준으로,
**(1) 월드모델로 만든 합성 데이터의 품질**과 **(2) 합성 데이터로 학습했을 때 real 대비 성능이 오르는지**를 작은 규모로 확인한 실험입니다.
GPU는 RTX 4090 1장, 학습은 데이터 1,000개 / batch size 1 기준입니다.

## TL;DR

| 실험 | 결과 |
|---|---|
| 1. 합성 클립 품질 | 움직임은 실제의 약 3.7배로 크고, 시간 일관성은 낮습니다(0.945 vs 0.972). 프레임마다 로봇 팔 형태/색이 바뀌는 아티팩트가 자주 보입니다. CLIP 기반 phase 판별은 실제·합성 모두 무작위 수준이라 이 지표로는 품질을 판단하기 어렵습니다. |
| 2. real vs synthetic 학습 (1,000장, bs=1, 3 seed) | **real 93.0% ± 1.6** / **synthetic 87.6% ± 0.4** / **real+synthetic 93.3% ± 2.0** (acc). 합성만으로는 약 5%p 낮고, real에 합성을 더해도 차이는 +0.3%p로 seed 분산 안에 있어 **유의미한 상승은 확인되지 않았습니다.** |

## 실험 설정

- **데이터**: `lerobot/svla_so100_pickplace` — 50 에피소드, 19,631프레임, 30 fps, top 카메라 사용
- **Split**: 에피소드 0–34 = 학습/합성 조건(conditioning) 소스, 35–49 = 평가 전용(합성 생성에 전혀 사용 안 함)
- **Phase 라벨 (자동 생성)**: 그리퍼 action(dim 5)으로 프레임마다 3개 phase를 부여
  - `0 approach`: 그리퍼가 열린 뒤 큐브를 잡기 전
  - `1 transport`: 큐브를 잡고 이동 중
  - `2 release`: 그리퍼를 다시 열어 놓는 구간 이후
  - 50개 에피소드 모두에서 3개 phase가 검출되었습니다 (`src/phase_labels.py`). hold 그리퍼 값이 에피소드마다 달라서 상대 임계값을 사용했습니다.

## 실험 1: 월드모델 합성 데이터 탐색

### 모델과 방법

- **월드모델**: `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (image+text → video, Apache-2.0, 비게이트)
- 원래 계획은 NVIDIA **Cosmos-Predict2**였지만, 공식 가중치(`nvidia/Cosmos-Predict2-2B-Video2World`, `nvidia/Cosmos-Predict2-2B-Sample-Action-Conditioned`)가 HF에서 **gated**라서 익명 접근이 401로 막혔습니다. 라이선스 동의와 HF 토큰이 있으면 같은 파이프라인에서 Cosmos로 교체할 수 있도록 코드를 짰습니다(모델 경로 한 줄 변경).
- **절차** (`src/gen_synthetic.py`)
  1. 학습 에피소드의 실제 프레임 중 phase `p = k % 3`인 프레임을 무작위로 골라 첫 프레임(conditioning image)으로 사용
  2. phase별 프롬프트 4개 중 하나를 사용 (아래)
  3. 480×640, 25프레임 생성 (30 steps, guidance 5.0, 클립당 약 28초, RTX 4090)
  4. 프레임 5, 7, …, 23 (10장)을 샘플로 저장하고, 해당 phase로 라벨링
- 생성 규모: **100 클립 × 10프레임 = 1,000 합성 샘플** (phase 340 / 330 / 330)

### 사용한 프롬프트

| phase | 프롬프트 (paraphrase 4개를 순환 사용) |
|---|---|
| 0 approach | "A robot arm with a gripper moves toward a cube on a table, the gripper is open and not yet holding the cube." / "The SO-100 robot arm reaches down toward the cube on the table with its gripper open." / "A robotic arm approaches a small cube on a tabletop with an open gripper, camera fixed." / "The robot gripper slowly moves toward the cube, fingers spread open, before grasping." |
| 1 transport | "A robot arm holds a cube firmly in its gripper and carries it across the table." / "The SO-100 robot arm lifts the grasped cube and moves it toward a box." / "A robotic arm transports a cube in its closed gripper over the tabletop toward the box." / "The robot gripper keeps the cube grasped while the arm moves it through the workspace." |
| 2 release | "A robot arm opens its gripper and releases the cube into a box on the table." / "The SO-100 robot arm lowers the cube into the box and opens the gripper to drop it." / "A robotic arm places a cube inside a box and then pulls the gripper back." / "The robot gripper spreads open and lets go of the cube above the box." |

- Negative prompt: `blurry, distorted, low quality, static, extra limbs, text, watermark, jittery motion`
- 전체 클립별 conditioning 프레임, 프롬프트, 출력 프레임 목록: [`results/synthesis_plan.json`](results/synthesis_plan.json), [`results/synthetic_manifest.csv`](results/synthetic_manifest.csv)

### 결과 예시

![synthetic examples](results/samples/synthetic_examples.png)

각 행: 왼쪽 첫 칸은 conditioning 실제 프레임, 나머지 4칸은 생성 프레임 (f5, f11, f17, f23). 샘플 영상: [`clip000_phase0.mp4`](results/samples/clip000_phase0.mp4), [`clip001_phase1.mp4`](results/samples/clip001_phase1.mp4), [`clip002_phase2.mp4`](results/samples/clip002_phase2.mp4)

**관찰**
- 장면 배경, 테이블, 큐브 위치는 대체로 유지됩니다.
- 로봇 팔의 **형태와 색이 프레임 사이에서 바뀌는 경우**가 많습니다(예: 흰색 팔이 붉은 팔로 변함). 실제 SO-100과 다른 로봇처럼 보이는 프레임이 있습니다.
- phase 1(운반)에서도 큐브가 그리퍼에 명확히 쥐어져 있지 않은 클립이 있어, **프롬프트가 의도한 물리 상태가 항상 맞게 생성되지 않습니다.** 이는 합성 라벨 노이즈로 이어집니다.

### 품질 지표 (`src/eval_synth_quality.py` → `results/exp1_quality.json`)

| 지표 | 합성 (1,000) | 실제 참조 (900) | 해석 |
|---|---|---|---|
| CLIP zero-shot phase 정확도 (chance 0.33) | 0.325 | 0.282 | 두 값 모두 무작위 수준. **이 지표는 phase 구분력이 낮아 품질 판단에 쓰기 어렵습니다.** |
| 프롬프트 margin (own − other phase, CLIP) | +0.0008 | −0.0001 | 두 값 모두 0에 가까워 판별력 없음 |
| 실제 train 프레임과의 최근접 CLIP 유사도 | 0.864 | 0.977 (leave-one-out) | 합성은 실제와 덜 비슷함 (새로움 또는 아티팩트) |
| 연속 프레임 CLIP 유사도 (2프레임 간격) | 0.945 | 0.972 | 합성이 시간 일관성이 낮음 |
| 프레임 간 평균 픽셀 변화 (|ΔI|, [0,1]) | 0.039 | 0.011 | **합성 움직임이 약 3.7배 큼** (떨림/변형 가능성) |

## 실험 2: real vs synthetic으로 phase 분류 모델 학습

### 설정 (`src/train_eval.py`)

- **모델**: ImageNet 사전학습 ResNet-18 (timm), 분류 헤드 3-class, 입력 240×320
- **학습**: AdamW, lr 1e-4 (cosine), weight decay 1e-4, **batch size 1**, **3 epochs**, bf16 autocast
  - batch size 1이라 BatchNorm 통계를 동결(eval 모드)했습니다.
- **학습 데이터** (모두 1,000장 기준, class-balanced)
  - `real`: 학습 에피소드(0–34)의 실제 프레임 1,000장 (334 / 333 / 333)
  - `synth`: 월드모델 합성 프레임 1,000장 (340 / 330 / 330), 라벨은 의도한 phase
  - `real+synth`: 위 두 세트를 합친 2,000장 (같은 epoch 수이므로 **스텝 수가 2배**)
- **평가 데이터**: 평가 전용 에피소드(35–49)의 실제 프레임을 5프레임 간격으로 샘플링한 1,198장 (567 / 280 / 351)
- **반복**: seed 0, 1, 2

### 결과

| 학습 데이터 | 학습 샘플 수 | Accuracy (mean ± std) | Macro-F1 (mean ± std) |
|---|---|---|---|
| real | 1,000 | **0.930 ± 0.016** | **0.919 ± 0.016** |
| synth | 1,000 | 0.876 ± 0.004 | 0.855 ± 0.004 |
| real + synth | 2,000 | 0.933 ± 0.019 | 0.921 ± 0.021 |

seed별 원본 수치: [`results/exp2_results.json`](results/exp2_results.json), 요약: [`results/exp2_summary.csv`](results/exp2_summary.csv)

### 해석

- **합성만으로 학습하면 실제 데이터보다 약 5.4%p 낮습니다** (0.876 vs 0.930). 실제 평가 장면과의 도메인 차이와 합성 라벨 노이즈가 원인으로 보입니다.
- **real에 합성을 더한 경우 +0.3%p**이며 seed 표준편차(약 2%p) 안에 있어 **성능 향상이라고 말할 수 없습니다.** 또한 합성 추가로 스텝이 2배가 되었으므로, 순수한 데이터 효과인지 구분되지 않습니다.
- 이번 조건(1,000장, 3 epoch, 단일 모델 구조)에서는 **"합성 데이터를 추가하면 성능이 오른다"는 근거를 얻지 못했습니다.** 실험 1에서 확인한 아티팩트와 라벨 노이즈가 주된 제약입니다.

## 한계

- **월드모델 교체**: 공식 Cosmos는 gated라 Wan2.2-TI2V-5B로 대체했습니다. 로봇 특화 월드모델(Cosmos 등)의 결과와는 다를 수 있습니다.
- **액션 조건 없음**: 텍스트+첫 프레임 조건 생성이라 로봇 action 라벨을 합성 데이터에 붙이지 못했습니다. 그래서 downstream 과제를 action 회귀가 아니라 **phase 분류**로 설정했습니다.
- **합성 라벨 = 의도한 phase**: 실제로 생성된 프레임이 그 phase를 보이는지 검증하지 않았습니다. 학습된 분류기로 합성 프레임의 라벨 일치율을 측정하는 것이 다음 단계입니다.
- **CLIP 지표의 한계**: 이 과제에서는 phase를 구분하지 못해 결론에 쓰지 않았습니다.
- **규모**: 1,000장, 3 epoch, seed 3개로 작은 실험입니다. 차이가 작은 경우(real vs real+synth)는 더 많은 seed가 필요합니다.
- **phase 라벨 근사**: 그리퍼 신호 기반 자동 라벨이라 경계 프레임에 오차가 있을 수 있습니다.

## 재현 방법

```bash
# 환경 (프로젝트 venv): transformers==4.57.6, huggingface_hub<1.0, diffusers>=0.35, timm, open_clip_torch, av, pandas, scikit-learn
python -m venv --system-site-packages .venv && . .venv/bin/activate
pip install "transformers==4.57.6" "huggingface_hub>=0.34,<1.0" "diffusers>=0.35" accelerate imageio imageio-ffmpeg av open_clip_torch pandas pyarrow timm scikit-learn

# 데이터/모델: lerobot/svla_so100_pickplace (dataset), Wan-AI/Wan2.2-TI2V-5B-Diffusers → /home/euiyul/models/...
cd src
python extract_frames.py        # 240x320 프레임 캐시 (work/, git 제외)
python gen_synthetic.py         # 실험 1: 100 클립 생성 (약 50분, RTX 4090)
python eval_synth_quality.py    # 실험 1 품질 지표
python train_eval.py            # 실험 2: real / synth / real+synth × 3 seed
```

경로(`/home/euiyul/...`)는 로컬 환경 기준이라 `src/common.py`에서 수정하면 됩니다. 대용량 산출물(프레임, 모델, 원본 영상)은 git에 포함하지 않았습니다.

## 리포 구조

```
src/
  common.py            # 경로, split, phase 프롬프트
  phase_labels.py      # 그리퍼 기반 phase 라벨링
  extract_frames.py    # 프레임 캐시
  gen_synthetic.py     # 실험 1: 월드모델 합성
  eval_synth_quality.py# 실험 1: 품질 지표
  train_eval.py        # 실험 2: 학습/평가
results/
  exp1_quality.json, exp2_results.json, exp2_summary.csv
  synthesis_plan.json, synthetic_manifest.csv
  samples/             # 예시 그림과 샘플 클립
```
