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

## 파이프라인

1. **데이터 준비** – 배경 제거 이미지와 차체 마스크 사용, 클래스 폴더명이 라벨
2. **분할** – StratifiedKFold 5-Fold (seed 42), 분할 정보는 JSON으로 저장
3. **오프라인 색상 증강** – 폴드별 train만 증강, val은 원본 복사
4. **학습** – 384×384 입력, ResNeXt50_32x4d(ImageNet 사전학습) + 계층 분류 헤드
   - 처음 10에폭은 그룹 헤드만 학습한 뒤 클래스 손실 비중을 점진적으로 키움
   - 차등 학습률(백본 1e-4 / 클래스 헤드 2e-4), AdamW + OneCycleLR, FP16 + gradient accumulation
5. **추론** – 폴드 모델 확률 평균, 그룹 확신도가 높을 때 해당 그룹 클래스 확률 보정 → 396열 확률 CSV

## 내 역할

- **클래스 그룹핑:** 396개 클래스를 브랜드·계열 기준으로 직접 분류 ([`self_classification.txt`](self_classification.txt) → [`car_class_mapping.csv`](car_class_mapping.csv)의 `new_group`). 계층 분류의 1차 라벨로 사용
- **색 편향 진단:** 학습 이미지의 차체 색 분포를 집계해 검은색 쏠림(약 70%)을 확인 → 색상 증강 도입 근거
- **혼동 분석:** 자주 헷갈리는 클래스 쌍과 브랜드 내/간 혼동 비율 분석 ([`analysis/confusion_analysis.py`](resnext_car_classification/analysis/confusion_analysis.py))

## 폴더 구조

```
├── car_class_mapping.csv          # 원본 클래스 → 브랜드 → 그룹(10개) 매핑
├── self_classification.txt        # 클래스 수작업 분류 메모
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
