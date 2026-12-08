# 분리수거 AI · YOLO26s

휴대폰으로 촬영한 사진에서 페트병, 유리, 비닐, 종이, 캔, 일반 플라스틱을 탐지하는 모델이다. 학습 데이터에는 각 클래스가 등장하는 사진이 5,000장씩 있다. 한 사진에 여러 클래스가 등장해 실제 학습 이미지는 27,967장이다. 검증 981장과 테스트 977장은 별도로 구성했다. 데이터 출처와 준비 방법은 [데이터 구성 문서](docs/data-sources.md)에 정리했다.

## 측정 결과

목표는 **각 클래스의 AP@50이 85% 이상**인 것이다. 검증에서 여섯 클래스 중 가장 낮은 AP@50이 가장 높았던 체크포인트를 선택했다. 이 모델의 고정 테스트셋 **mAP@50은 96.29%**였다. 실제 휴대폰 촬영 환경에서의 성능은 별도의 촬영·라벨링 데이터로 측정할 수 있다.

| ID | 클래스 | 테스트 객체 수 | 테스트 AP@50 |
|---:|---|---:|---:|
| 0 | 페트병 | 143 | 96.00% |
| 1 | 유리 | 152 | 97.05% |
| 2 | 비닐 | 150 | 97.07% |
| 3 | 종이 | 156 | 94.75% |
| 4 | 캔 | 146 | 97.01% |
| 5 | 일반 플라스틱 | 122 | 95.87% |

[클래스별 정밀도·재현율·AP](reports/test_per_class.json) · [최저 클래스 AP@50으로 선택한 에포크](reports/validation_selected.json) · [에포크별 학습 기록](reports/training_curve.csv)

### 2026년 12월 7일 학습의 혼동 행렬

추가 학습 `recycle6_5k_plus96`은 23에포크에서 끝났다. 학습 종료 시 Ultralytics가 자동 검증한 모델과 프로젝트 기준으로 최종 테스트한 모델은 선택 기준이 달랐다.

| 구분 | 체크포인트와 선택 기준 | 평가 데이터 | 혼동 행렬 |
|---|---|---|---|
| 학습 종료 시 검증 | 17에포크 `best.pt` · Ultralytics가 선택 | 검증 981장, 정답 객체 891개 | [건수](reports/validation_confusion_matrix.png) · [정규화](reports/validation_confusion_matrix_normalized.png) |
| 최종 테스트 | 15에포크 `best_min_ap50.pt` · 검증에서 최저 클래스 AP@50이 가장 높았던 모델 | 테스트 977장, 정답 객체 869개 | [건수](reports/test_confusion_matrix.png) · [정규화](reports/test_confusion_matrix_normalized.png) |

검증 그림은 `six5000/runs/recycle6_5k_plus96/`, 테스트 그림은 `six5000/runs/recycle6_5k_plus96_test/`에서 가져왔다. 테스트 mAP@50 **96.29%**는 15에포크 모델의 측정값이다. 행렬의 가로축은 정답, 세로축은 예측이다. 예를 들어 최종 테스트 그림에서 정답이 캔이고 예측이 유리인 칸의 값은 7이다.

## 로컬 학습과 테스트

PyCharm에서 `ai/recycling`을 프로젝트로 열고 같은 폴더를 작업 디렉터리로 지정한다. 아래 명령은 이 폴더에서 실행한다.

1. Python 3.12 가상환경을 만들고 GPU 드라이버와 호환되는 CUDA용 PyTorch와 torchvision을 설치한다. 이후 `python -m pip install -r requirements.txt`를 실행한다. 기록된 학습 환경은 RTX 5070 Ti Laptop GPU, PyTorch 2.14.1+cu132, Ultralytics 8.4.176이었다.
2. 준비한 이미지와 YOLO 라벨을 `six5000/dataset/images/{train,val,test}`와 `six5000/dataset/labels/{train,val,test}`에 넣는다. [클래스 순서](six5000/dataset/data.yaml)와 라벨 ID가 일치해야 한다. 아래 명령으로 이미지·라벨 쌍과 클래스별 사진 수를 검사하고 로컬에 `READY.json`을 생성한다.

   ```powershell
   python recycle6_5000_tools/run_when_ready.py --project-root . --data six5000/dataset/data.yaml --mark-ready
   ```

3. 추가 학습에 사용할 YOLO26s 체크포인트를 `weights/start.pt`에 두고 아래 명령을 실행한다. 원래 실험은 직전 실행의 4번째 에포크에서 저장한 `last.pt`를 초기 가중치로 사용했다. 동일한 실측값을 재현하려면 당시 데이터와 체크포인트가 필요하다. 새로운 실험으로 학습할 때는 새 이름을 사용한다.

   ```powershell
   python recycle6_5000_tools/run_when_ready.py --project-root . --data six5000/dataset/data.yaml --project six5000/runs --name recycle6_5k_plus96 --initial-weights weights/start.pt --epochs 96 --patience 6
   ```

   PyCharm ▶로 실행하려면 Python 실행 구성의 **스크립트**에 `recycle6_5000_tools/run_when_ready.py`를 지정하고, **스크립트 인자**에 위 명령의 `--project-root`부터 입력한다. 같은 실행을 중단한 뒤 같은 인자로 다시 실행하면 해당 실행의 `last.pt`에서 재개한다.

4. 학습이 완료되면 검증으로 선택한 `weights/best_min_ap50.pt`로 테스트를 자동 실행한다. 보유한 체크포인트로 평가만 다시 하려면 다음 명령을 사용한다.

   ```powershell
   python recycle6_5000_tools/train.py --project-root . --data six5000/dataset/data.yaml --project six5000/runs --name recycle6_manual_test --test six5000/runs/recycle6_5k_plus96/weights/best_min_ap50.pt
   ```

추가 학습은 입력 640px, 배치 16, AdamW, 초기 학습률 0.00045, 시드 42로 최대 96에포크를 설정했다. 23에포크까지 학습했고, 15번째 에포크의 가중치를 최종 평가에 사용했다. 체크포인트와 데이터의 SHA-256은 [테스트 결과](reports/test_per_class.json)에 기록돼 있다.

## 이전 실험

- `scripts/convert_actual.py`와 `scripts/finalize_tr2.py`는 초기 OnSeMiRo 5클래스 데이터의 라벨 변환·분할에 사용한 코드다. [5클래스 학습 곡선](reports/earlier_runs/tr2_five_class_training_curve.csv)
- 루트의 `train.py`와 `evaluate.py`는 일반 플라스틱을 추가한 초기 6클래스 실험용이다. [초기 6클래스 검증 결과](reports/earlier_runs/six_class_validation_selected.json)
- `train_5000.py`는 기존 6클래스 체크포인트와 작업 기록을 갖춘 PyCharm 프로젝트에서 이어학습하거나 진행 상황을 확인할 때 사용한다.
