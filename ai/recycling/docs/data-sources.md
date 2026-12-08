# 6종 분리수거 데이터의 출처와 구성

YOLO26s 실험에 사용한 고정 분할은 학습 27,967장, 검증 981장, 테스트 977장이다. 학습 사진 중 256장은 대상이 없는 배경이다. 각 클래스는 5,000장의 학습 사진에 등장한다. 사진 한 장에 종이와 캔이 함께 있으면 두 클래스의 사진 수에 각각 1장씩 집계되므로 클래스별 사진 수를 더한 값은 전체 사진 수와 다르다.

## 출처별 학습 사진

표는 로컬 데이터 준비 기록에서 최종 선정된 사진을 집계한 것이다. 검증과 테스트에는 기존 6종 TR2 데이터의 고정 분할을 사용했다. 추가 출처에서 배포한 검증·테스트 사진은 학습 데이터와의 겹침을 검사하는 데 사용했다.

| 최종 학습 사진 | 페트병 | 유리 | 비닐 | 종이 | 캔 | 일반 플라스틱 | 배포 워크스페이스 / 프로젝트 · 버전 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 6,764 | 1,126 | 1,190 | 1,160 | 1,194 | 1,146 | 702 | [onsemiro/tr2-afvax · v1](https://universe.roboflow.com/onsemiro/tr2-afvax/dataset/1) |
| 3,694 | 1,061 | 590 | 627 | 523 | 534 | 406 | [new-workspace-yzhzy/ebetsu-waste-object-detection-akear · v7](https://universe.roboflow.com/new-workspace-yzhzy/ebetsu-waste-object-detection-akear/dataset/7) |
| 2,946 | 582 | 831 | 1,021 | 816 | 804 | 1,084 | [eovk01100-gmail-com/recyclable-waste_v2 · v1](https://universe.roboflow.com/eovk01100-gmail-com/recyclable-waste_v2/dataset/1) |
| 2,806 | 919 | 582 | 0 | 488 | 400 | 417 | [tri-vu-minh/project-j · v2](https://universe.roboflow.com/tri-vu-minh/project-j/dataset/2) |
| 2,166 | 1,063 | 583 | 0 | 0 | 534 | 0 | [siriang/can-glass-pet-other · v1](https://universe.roboflow.com/siriang/can-glass-pet-other/dataset/1) |
| 1,599 | 0 | 0 | 1,392 | 0 | 0 | 207 | [kamolchai-keawklangmoeng-xclpk/plastic-bag-qgdpc · v1](https://universe.roboflow.com/kamolchai-keawklangmoeng-xclpk/plastic-bag-qgdpc/dataset/1) |
| 1,570 | 0 | 0 | 527 | 506 | 0 | 555 | [colorwaste/colorwaste-white-bg-dsezg · v4](https://universe.roboflow.com/colorwaste/colorwaste-white-bg-dsezg/dataset/4) |
| 1,551 | 0 | 0 | 0 | 489 | 520 | 543 | [trash-sgglo/-11-1gnfr · v1](https://universe.roboflow.com/trash-sgglo/-11-1gnfr/dataset/1) |
| 1,076 | 0 | 588 | 0 | 494 | 0 | 0 | [material-identification/garbage-classification-3 · v2](https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2) |
| 792 | 249 | 0 | 0 | 0 | 0 | 543 | [sridhar-k-pl4oo/plastic-bottle-brx9o · v1](https://universe.roboflow.com/sridhar-k-pl4oo/plastic-bottle-brx9o/dataset/1) |
| 582 | 0 | 582 | 0 | 0 | 0 | 0 | [glass-cqigu/glass-bottle-zwhlv · v5](https://universe.roboflow.com/glass-cqigu/glass-bottle-zwhlv/dataset/5) |
| 573 | 0 | 54 | 0 | 0 | 519 | 0 | [snapcyclev2/snapcycle-4vdlw · v1](https://universe.roboflow.com/snapcyclev2/snapcycle-4vdlw/dataset/1) |
| 543 | 0 | 0 | 0 | 0 | 0 | 543 | [work2-rjplo/bottle-cap-oiuwp · v2](https://universe.roboflow.com/work2-rjplo/bottle-cap-oiuwp/dataset/2) |
| 520 | 0 | 0 | 0 | 0 | 520 | 0 | [riumin/cans-avukd · v2](https://universe.roboflow.com/riumin/cans-avukd/dataset/2) |
| 415 | 0 | 0 | 0 | 415 | 0 | 0 | [thesis-project-7en8q/paper-detection-nwkyb · v3](https://universe.roboflow.com/thesis-project-7en8q/paper-detection-nwkyb/dataset/3) |
| 254 | 0 | 0 | 254 | 0 | 0 | 0 | [serp-plastic-bags/serp-plastic-bags-kpspn · v2](https://universe.roboflow.com/serp-plastic-bags/serp-plastic-bags-kpspn/dataset/2) |
| 97 | 0 | 0 | 0 | 75 | 23 | 0 | [3rdmc/10k · v3](https://universe.roboflow.com/3rdmc/10k/dataset/3) |
| 19 | 0 | 0 | 19 | 0 | 0 | 0 | [nguyet-nhi/waste_classification-pgfcg · v1](https://universe.roboflow.com/nguyet-nhi/waste_classification-pgfcg/dataset/1) |
| **27,967** | **5,000** | **5,000** | **5,000** | **5,000** | **5,000** | **5,000** | **합계** |

검토 후 학습 사진이 0장이었던 출처는 다음 두 곳이다. [kuanv1/gosort_new-guw0y · v3](https://universe.roboflow.com/kuanv1/gosort_new-guw0y/dataset/3) · [trash-seeker/trash-seeking · v1](https://universe.roboflow.com/trash-seeker/trash-seeking/dataset/1)

위 버전들의 로컬 출처 기록에는 CC BY 4.0이 기재돼 있다. 배포자, 버전과 원본 배포 페이지는 표의 링크로 확인할 수 있다. 이 프로젝트는 원본 라벨을 6개 클래스 번호로 통일하고, 중복 후보와 불명확한 샘플을 선별했다. 원본 이미지와 개별 라벨을 받거나 다시 배포할 때는 사용할 버전의 배포 조건을 해당 페이지에서 확인한다. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 같은 형식으로 데이터 구성하기

아래 명령은 `ai/recycling` 디렉터리에서 실행한다. 기존에 구성된 데이터셋이 있으면 `six5000/dataset/` 아래에 `images/{train,val,test}`와 `labels/{train,val,test}`를 배치하고 아래의 데이터 검사로 이동한다. 프로젝트에서 사용한 클래스 번호는 페트병 0, 유리 1, 비닐 2, 종이 3, 캔 4, 일반 플라스틱 5이다.

직접 구성하려면 다음 두 입력이 필요하다.

1. **기존 6종 TR2 데이터셋**을 `datasets/recycling6/`에 둔다. `audit/manifest.csv`에는 `image,label,split,source_image,group_id,image_sha256,label_sha256` 열이 필요하다. 파일 경로는 해당 데이터셋 폴더를 기준으로 읽는다.
2. **추가 출처에서 검토를 마친 YOLO 이미지·라벨·CSV**를 준비한다. 기본 검색 위치는 `six5000_sources/**/manifest.csv`이다. 각 CSV의 필수 열은 `source,split,image,label,origin,license,source_url`이다. 이미지·라벨 경로는 CSV가 있는 폴더를 기준으로 지정하고, 원본 식별자에는 `origin`, 촬영 그룹이 있으면 `group`, 배포 증강본이면 `variant=augmented`를 사용한다. 라벨의 첫 번째 숫자는 위의 0~5 클래스 번호로 미리 변환해야 한다. 원본 Roboflow ZIP만으로는 선별 이력과 이 CSV가 만들어지지 않는다. 원래 실험과 정확히 같은 구성에는 당시의 입력 이미지·라벨과 검토 목록이 필요하다.

선별기는 출처 내 원본 식별자와 촬영 그룹이 알려진 경우 이를 사용하고, 파일의 SHA-256과 지각 해시 및 축소 이미지의 차이를 이용해 중복 후보를 거른다. 외부 자료에서는 배포자가 만든 변형이 포함될 수 있다. 입력 자료에는 원본 이미지, 변형 여부 및 촬영 그룹에 대해 확인 가능한 정보를 그대로 기록한다. 고정 검증·테스트 분할 사이에 동일한 SHA-256 또는 알려진 촬영 그룹이 발견되면 구성을 중단한다.

```powershell
python scripts/prepare_balanced.py --base datasets/recycling6 --exclude-source edwin --exclude-source nonbio-datasets/non-bio-rdx9y/1 --output six5000/rebuilt_dataset
```

`--manifest 경로`를 여러 번 지정하면 나열한 CSV만 읽는다. 기본 설정은 클래스당 5,000장, 난수 시드 42, 기존 데이터의 배경 사진 최대 256장이다. `--report-only`를 추가하면 사진을 복사하기 전에 선별 결과를 볼 수 있다. 필요한 패키지는 NumPy, OpenCV, PyYAML 및 `scipy.optimize.milp`를 제공하는 SciPy이다.

처음 만든 데이터는 `six5000/rebuilt_dataset/`에 생성된다. 이 폴더의 `images`, `labels`, `audit` 세 폴더를 저장소의 `six5000/dataset/` 아래에 배치한다. 이미 구성된 다른 데이터가 있으면 별도 폴더에서 검사한다. 생성된 개별 파일 목록에는 로컬 경로가 들어가므로 개인 작업 공간에 둔다.

## 이미지·라벨 검사

```powershell
python recycle6_5000_tools/run_when_ready.py --mark-ready --project-root . --data six5000/dataset/data.yaml
```

위 명령은 로컬의 실제 이미지와 라벨을 검사해 `six5000/dataset/READY.json`을 생성한다. 저장소의 [실험 당시 데이터 집계](../reports/dataset_summary.json)에는 클래스 순서, 분할별 사진·박스 수, 데이터 지문을 기록했다. 데이터 지문은 각 분할의 실제 이미지와 라벨 바이트로 계산된다. YAML의 줄바꿈이 달라지면 YAML 파일 해시도 달라지므로 파일을 복사하거나 새로 생성한 경우 위 명령으로 현재 파일을 다시 검사한다.
