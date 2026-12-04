# Hecto AI Challenge – 중고차 이미지 차종 분류

데이콘 **「HAI! Hecto AI Challenge: 2025 상반기 헥토 채용 AI 경진대회」** 참가 코드입니다.
중고차 사진 한 장으로 **396개 차종(모델 + 연식)** 의 확률을 예측합니다.

- **결과:** 700팀 이상 중 **상위 9%**
- **기간:** 2025.05 ~ 2025.06 (팀 프로젝트)
- **스택:** PyTorch 2.7, torchvision, albumentations, scikit-learn

## 핵심 아이디어

| 문제 | 접근 |
| --- | --- |
| 같은 모델의 세대·연식·페이스리프트처럼 거의 똑같이 생긴 클래스가 많음 | 396개 클래스를 브랜드·계열 기준 **10개 그룹**으로 직접 분류하고, `그룹 → 세부 차종` **계층 분류** 헤드로 학습 |
| 학습 이미지의 약 70%가 검은색 차량 (색 편향) | 차체 마스크로 **차체 색만 바꾸는 색상 증강**(밝기 보존), 폴드의 train에만 적용해 검증 누수 방지 |
| 클래스 불균형, 약한 클래스 | 역빈도 클래스 가중치 + Focal Loss(γ=1.0) + F1 기반 **적응형 클래스 가중치** |
| 어디서 틀리는지 파악 | 5-Fold 결과를 모은 **혼동 분석**(Top-K 혼동 쌍, 브랜드 내/간 혼동 비율) |

### 계층 분류 구조

```mermaid
flowchart LR
    A[차량 이미지<br/>384×384] --> B[ResNeXt50 / ResNet50<br/>백본]
    B --> C[그룹 헤드<br/>10개 그룹]
    B --> D[클래스 헤드<br/>396개 차종]
    C -->|그룹 확신도 > 0.8이면<br/>해당 그룹 클래스 확률 보정| E[최종 396개 클래스 확률]
    D --> E
```

- 그룹은 브랜드·계열 기준 10개이고, 숫자는 그룹에 속한 클래스 수입니다: 기아 58 · 현대 56 · BMW 49 · 미국 44 · 기타 독일차 42 · 유럽 프리미엄 39 · 일본/프랑스 37 · 벤츠 35 · 기타 21 · 제네시스 15
- 학습 초반 10에폭은 그룹 헤드만 학습하고, 이후 클래스 손실의 비중을 키웁니다.

### 색 편향

![학습 이미지 차체 색 분포](docs/images/color_distribution.png)

학습 이미지의 약 70%가 검은색이라, 모델이 색을 차종 단서로 외우지 않도록 차체 마스크 영역만 다른 색으로 바꾸는 증강을 넣었습니다. 드문 색일수록 더 많이 만들었습니다.

## 결과

### 대회 순위
- 700팀 이상 중 **상위 9%**

### 5-Fold 교차검증 (학습 이미지 33,137장, 폴드당 약 6,628장)
아래 값은 각 폴드의 검증셋에서 잰 수치를 5개 폴드에 걸쳐 평균한 것입니다. 대회 리더보드 점수와는 다릅니다.

| 백본 | 체크포인트 결합 방식 | Log Loss ↓ | Accuracy |
| --- | --- | --- | --- |
| ResNet50 | SWA | **0.0948** | **97.49%** |
| ResNet50 | 확신도 가중 평균 | 0.1073 | 97.39% |
| ResNet50 | 단순 평균 | 0.1106 | 97.41% |
| ResNeXt50 | 단순 평균 | 0.1018 | 97.47% |
| ResNeXt50 | 확신도 가중 평균 | 0.1023 | 97.47% |
| ResNeXt50 | SWA | 0.1044 | 97.46% |

- 두 백본 모두 정확도는 약 97.5%로 비슷했고, Log Loss는 **ResNet50 + SWA**가 가장 낮았습니다.
- 확신도·엔트로피 기반 **확률 보정(calibration)은 모두 보정하지 않은 경우보다 Log Loss가 나빠져서** 최종적으로 적용하지 않았습니다.
  - 예: ResNet50 평균 0.1067(보정 없음)에서 0.1072~0.1496(보정 적용)으로 상승

## 혼동 분석: 어디서 틀렸나

클래스별 검증 정확도를 보면 396개 중 180~192개 클래스는 100%였고, 정확도가 90% 미만인 클래스는 28~29개였습니다.
가장 많이 틀린 클래스는 대부분 **이름만 조금 다른 형제 클래스가 따로 있는 경우**였습니다.

| 정확도 낮은 클래스 | ResNet50 | ResNeXt50 | 함께 있는 비슷한 클래스 |
| --- | --- | --- | --- |
| 아반떼_CN7_2021_2023 | 66.7% | 70.2% | 아반떼_하이브리드_CN7_2021_2023, 아반떼_N_2022_2023 |
| GLC_클래스_X253_2020_2022 | 67.1% | 72.9% | GLC_클래스_X253_2017_2019, GLC_클래스_X253_2023 |
| K8_2022_2024 | 67.5% | 70.0% | K8_하이브리드_2022_2024 |
| 트레일블레이저_2021_2022 | 70.9% | 74.7% | 트레일블레이저_2023 |
| 스팅어_2018_2020 | 76.1% | 79.5% | 스팅어_마이스터_2021_2023 |
| 4시리즈_G22_2021_2023 / 2024_2025 | 76.2% / 79.2% | – / 80.5% | 서로가 형제 클래스 (연식만 다름) |
| 3008_2세대 / 5008_2세대 | 80.5% / 80.0% | 78.2% / 78.7% | 같은 플랫폼의 푸조 SUV |

- **틀린 유형:** 대부분 같은 브랜드 안에서 하이브리드/일반, 연식 구간, 페이스리프트 전후를 구분하지 못한 경우입니다. 외관 차이가 엠블럼이나 범퍼처럼 작은 부분뿐이어서 사진만으로는 사람도 구분하기 어렵습니다.
- **계층 분류와의 관계:** 틀린 쌍이 대부분 같은 그룹 안에 있어서, 그룹을 먼저 고르는 단계로는 풀리지 않는 문제였습니다. 남은 오차는 그룹 안의 세부 차종 구분에서 나옵니다.
- **개선 방향:** 형제 클래스끼리 묶어 따로 학습하는 세부 분류기, 엠블럼·램프 부위를 크게 보는 고해상도 크롭

> 위 표의 "비슷한 클래스"는 `car_class_mapping.csv`의 클래스 이름으로 짝지은 것입니다. 실제로 어느 클래스로 잘못 예측했는지(혼동 행렬)는 [`confusion_analysis.py`](resnext_car_classification/analysis/confusion_analysis.py)를 실행하면 확인할 수 있습니다.

## 파이프라인

1. **데이터 준비** – 배경 제거 이미지와 차체 마스크 사용, 클래스 폴더명이 라벨
2. **분할** – StratifiedKFold 5-Fold (seed 42), 분할 정보는 JSON으로 저장
3. **오프라인 색상 증강** – 폴드별 train만 증강, val은 원본 복사
4. **학습** – 384×384 입력, ResNeXt50_32x4d(ImageNet 사전학습) + 계층 분류 헤드
   - 처음 10에폭은 그룹 헤드만 학습한 뒤 클래스 손실 비중을 점진적으로 키움
   - 차등 학습률(백본 1e-4 / 클래스 헤드 2e-4), AdamW + OneCycleLR, FP16 + gradient accumulation
5. **추론** – 폴드 모델 확률 평균, 그룹 확신도가 높을 때 해당 그룹 클래스 확률 보정 → 396열 확률 CSV

## 내 역할

- **클래스 그룹핑:** 396개 클래스를 브랜드·계열 기준으로 직접 분류 ([`docs/self_classification.txt`](docs/self_classification.txt) → [`car_class_mapping.csv`](car_class_mapping.csv)의 `new_group`). 계층 분류의 1차 라벨로 사용
- **색 편향 진단:** 학습 이미지의 차체 색 분포를 집계해 검은색 쏠림(약 70%)을 확인 → 색상 증강 도입 근거
- **혼동 분석:** 자주 헷갈리는 클래스 쌍과 브랜드 내/간 혼동 비율 분석 ([`analysis/confusion_analysis.py`](resnext_car_classification/analysis/confusion_analysis.py))

## 폴더 구조

```
├── car_class_mapping.csv          # 원본 클래스 → 브랜드 → 그룹(10개) 매핑
├── docs/
│   ├── self_classification.txt    # 클래스 수작업 분류 메모
│   └── images/                    # README 그림
├── requirements.txt
├── resnext_car_classification/    # 최종 ResNeXt50 기반 구현
│   ├── config/                    # 경로·하이퍼파라미터 설정
│   ├── cross_validation/          # Stratified K-Fold 분할
│   ├── post_augmentation/         # 마스크 기반 색상 증강 (오프라인)
│   ├── dataset/                   # Dataset, albumentations 증강
│   ├── model/                     # 백본 + 계층 분류 헤드
│   ├── train/                     # Trainer, Focal Loss, SAM 계열 옵티마이저
│   ├── analysis/                  # 혼동 분석, 색 분포 분석
│   ├── train.py
│   └── test.py
└── resnet_car_classification/     # ResNet50 기반 비교 구현 (구조 동일)
```

## 실행 방법

### 1. 설치
Python 3.10+ 와 CUDA 환경의 PyTorch가 필요합니다.

```bash
pip install -r requirements.txt
```

### 2. 데이터 경로 설정
데이터는 저작권 문제로 포함하지 않았습니다(데이콘 제공). 데이터 루트를 환경변수로 지정하세요. 지정하지 않으면 `./data`를 사용합니다.

```
<HECTO_DATA_DIR>/
├── train/               # 클래스별 폴더 (배경 제거 이미지)
├── extracted_mask/      # 차체 마스크
├── test/
└── sample_submission.csv
```

```bash
export HECTO_DATA_DIR=/path/to/data        # Windows PowerShell: $env:HECTO_DATA_DIR="C:\path\to\data"
```

### 3. 색상 증강 → 학습 → 추론

```bash
python resnext_car_classification/post_augmentation/post_augmentation.py
python resnext_car_classification/train.py --all-folds
python resnext_car_classification/test.py
```

모델과 로그는 `resnext_car_classification/outputs/`에 저장됩니다.

## 팀

- [zzunnii](https://github.com/zzunnii) – 원본 저장소: [zzunnii/Hecto-AI-Challenge-CarClassification](https://github.com/zzunnii/Hecto-AI-Challenge-CarClassification)
- 본인

> 데이터의 저작권은 데이콘(Dacon)에 있습니다.
