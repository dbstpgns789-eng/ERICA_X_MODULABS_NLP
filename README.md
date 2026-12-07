# ERICA_X_MODULABS_NLP
ERICA × 모두의연구소 NLP 실습과 프로젝트 기록.

## 완료한 학습·프로젝트

- [01_Text_data: SentencePiece·MeCab 감성 분류와 노드 1·2 학습 기록](01_Text_data/README.md)
  - 실행 결과를 보존한 노트북, 네 조건 비교, 그래프·CSV, 질문·이해 과정과 회고를 함께 정리했다.
- [02_Sentiment_analysis: LSTM·CNN·MaxPool 및 한국어 Word2Vec 비교](02_Sentiment_analysis/README.md)
  - 테스트 85.64%·본문 비중복 85.49%, 동일 차원 대조 실험과 gensim 분석·회고·루브릭 근거를 정리했다.
- [05_News_summary_bot: 뉴스 요약봇 만들기](05_News_summary_bot/README.md)
  - 같은 기사 12건에서 LSTM이 생성한 제목과 Summa가 고른 문장을 비교했다.
- [07_Transformer_chatbot: 트랜스포머 챗봇 만들기](07_Transformer_chatbot/README.md)
  - 한국어 챗봇 데이터로 트랜스포머를 학습하고, 질문 바꿔치기와 사전 크기·정규화 2×2 실험으로 맥락에 맞지 않는 원인을 확인했다.

## 레포지토리 구조도

```bash
NaturalLanguageProcessing
├── 01_Text_data
│   ├── README.md / analysis.md
│   ├── notebooks/ / learning/
│   └── src/ / results/
├── 02_Sentiment_analysis
│   ├── README.md / analysis.md / environment.md
│   ├── notebooks/ / results/ / learning/
│   └── movie_review_report.html
├── 03_Seminar_1
│   ├── .ipynb
│   └── README.md
├── 04_Project_1
│   ├── .ipynb
│   └── README.md
├── 05_News_summary_bot
│   ├── news_summary.ipynb / README.md
│   └── results/
├── 06_SlowPaper
│   ├── .ipynb
│   └── README.md
├── 07_Transformer_chatbot
│   ├── 08_korean_chatbot.ipynb / 07_english_chatbot.ipynb
│   ├── README.md / analysis.md / PRT_original.md
│   ├── data.py / transformer.py / train.py 외 실험 스크립트
│   └── results/
├── 08_Seminar_2
│   ├── .ipynb
│   └── README.md
└── 09_Project_2
    ├── .ipynb
    └── README.md
```
