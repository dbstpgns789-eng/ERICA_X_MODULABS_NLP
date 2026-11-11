# 실행 환경과 재현 범위

## 확인된 환경

최신 사본은 Linux CPU에서 실행됐다. 초기 대화의 Windows 환경 수치를 최종 환경으로 옮기지 않았다.

| 항목 | 최신 사본의 저장 출력 |
|---|---|
| Python | 3.13.18 |
| 운영체제 / 작업 폴더 | Linux / /content |
| PyTorch | 2.14.1+cpu |
| pandas | 2.2.3 |
| NumPy | 2.4.6 |
| MeCab-ko Python 래퍼 | mecab-ko 1.0.3 |
| 손실 / 장치 | BCELoss / cpu |

gensim·gdown은 뒤쪽 설치 로그가 있다. 전체 최종 의존성 잠금 파일은 확보하지 않아 임의로 버전을 채우지 않았다. 초기 점검의 python-mecab-ko 미설치는 실제로 사용한 mecab-ko 래퍼의 실패를 뜻하지 않는다.

## 원본과 제출본

원본은 project/04-movie-review/notebooks/04_movie_review_executed_snapshot_20261110.ipynb에 바이트 그대로 별도 보존했다. 제출 패키지에 데이터·모델·원본 전체를 중복 포함하지 않았다.

유지한 코드 셀의 소스와 outputs는 원본과 비교했다. 학습용 질문·중단 안내·예전 설치 부록은 실험 보고서로 교체했다. 구형 Word2Vec.load 실패 셀과 대체된 파일 탐색·ko.bin 추출은 활성 실행 흐름에서 제외했다.

원래 LSTM은 같은 셀을 4번 실행한 뒤 5~10 반복문을 사용했다. 같은 훈련·저장 로직을 1~10 반복문으로 통합하고 CNN·MaxPool 저장 전에 results_dir를 생성하도록 고쳤다. 이 변경 셀은 execution_count=None, outputs=[]다. 기존 결과를 새 코드로 재현한 것처럼 표시하지 않았다.

원래 LSTM의 마지막 수동 실행과 5~10 로그는 results/lstm_original_saved_log.txt에 보존했다. 초반 1~3 콘솔 로그는 최신 사본에 모두 남지 않았으나 그래프와 비교표는 10 epoch를 반영한다. *_reported.csv의 초반 값은 앞서 사용자 출력에서 정리한 기록이다.

## 재현 방법과 범위

Python/Jupyter에 torch, numpy, pandas, matplotlib, scikit-learn, tqdm, mecab-ko==1.0.3, gensim, gdown을 준비하고 처음부터 실행한다. CPU 코드이며 GPU로 자동 전환하지 않는다. 전체 실행 시 5개 실험을 각각 10 epoch 수행한다. 네트워크와 충분한 디스크가 필요하며 체크포인트는 새로 생성된다.

원래 런타임의 체크포인트와 고정밀 결과 CSV를 별도로 제공받지는 않았다. 저장 표·그림·콘솔 출력을 근거로 정리했으며 전체 재학습·정확도 재평가는 수행하지 않았다. 실제 검증은 results/review_verification.json에 기록한다.

Word2Vec은 외부 공개 링크를 사용한다. 향후 접근 가능성·패키지 호환성은 다시 확인해야 한다. TSV 텍스트 벡터는 ko.bin의 원래 float와 비트 단위 동일성을 보장하지 않는다.

## 정리 과정에서 확인한 결과

노트북 스키마와 활성 코드 58개의 Python 문법, 유지한 57개 코드 셀의 소스·출력·실행 번호 일치, 원본 그림 4개의 바이트 일치, 저장 표 및 유사단어 60행, 문서 링크를 점검했다. 작은 CPU 합성 배치에서 세 구조의 유한한 (4,1) 출력·역전파·가중치 갱신과 검증 중 가중치 불변도 확인했다. 이 점검은 NSMC 전체 정확도의 재현이 아니다.
