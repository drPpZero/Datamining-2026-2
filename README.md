# 도서 추천 시스템
### 팀원: 손민서 (202422134) 신서윤 (202422162) 한지우 (202422091)

## 프로젝트 소개
Goodbooks-10k 데이터셋을 활용해 적절한 도서를 추천하는 추천 시스템을 구현하였습니다.

Collaborative Filtering, K-means Clustering, Apriori 알고리즘을 활용하여 총 다섯 가지 추천 방식을 구현하고, Random 및 Popularity 기반 추천을 Baseline으로 설정하여 추천 성능을 비교·분석하였습니다.

## Repository 구조
```
Datamining-2026-2/
├── .gitignore
├── README.md
├── main.py
├── data/
    ├── ratings.csv
    ├── books.csv
    ├── book_tags.csv
    └── tags.csv
└── results/
```
## Dataset

Goodbooks-10k

원저작자: Zygmunt Zajac

출처: https://github.com/zygmuntz/goodbooks-10k

라이선스: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

## Algorithms

User-based CF

사용자 간 선호 패턴의 유사도를 기반으로 추천

Item-based CF

도서 간 선호 패턴의 유사도를 기반으로 추천

K-means + User-based CF

동일한 사용자 군집 내에서 Collaborative Filtering 적용

K-means + Item-based CF

동일한 도서 군집 내에서 Collaborative Filtering 적용

Apriori

도서 간 동시 선호 연관 규칙을 기반으로 추천

## 실행 방법

라이브러리를 설치하기 위해, 아래 명령어를 터미널에 입력합니다.
```
pip install numpy pandas scipy scikit-learn mlxtend matplotlib umap-learn
```
이후 프로젝트 루트 디렉토리에서,
```
python main.py
```
를 입력해 실행할 수 있습니다.

시드값과 책, 사용자 수를 변경하고 싶다면 
```
python main.py --seed 1111 --books 2222 --users 3333
```
과 같이 입력 후 실행할 수 있습니다.

기본 값은 seed= 9875, books=2000, users=10000 입니다.

## 실행 결과
실행 결과는 results 폴더에 저장됩니다.

생성되는 파일은 총 5개로, 아래와 같습니다.

book cluster 별 tag를 분석한 ```cluster_tags.csv```
 
k-means clustering의 k 값 별 validation set 평가를 저장한 ```k_validation.csv```

최종 평가 결과를 저장한 ```test_results.csv```

user 및 book clustering 결과를 UMAP으로 시각화한 ```umap_books.png``` 및 ```umap_users.png```

## 데이터 전처리 및 평가

사용자별 도서 평점 기록을 Train, Validation, Test Set으로 약 8:1:1의 비율로 분할합니다.

Train Set을 이용해 알고리즘을 학습하고, Validation Set에서 K ∈ {10, 20, 30, 40, 50} 중 NDCG@10이 가장 높은 K를 선정합니다. 이후 Train Set과 Validation Set을 합쳐 다시 학습하고, Test Set에서 최종 추천 성능을 평가합니다.

평가 지표는 Recall@10과 NDCG@10을 사용합니다.

보고서에서는 다음과 같은 5개의 Seed와 5가지 데이터셋 크기를 조합하여 총 25회의 실험을 진행하였습니다.

Seeds: 42, 1234, 7777, 9875, 25565

(MAX_BOOKS, MAX_USERS): (500, 2500), (1000, 5000), (2000, 10000), (4000, 20000), (6000, 30000)
