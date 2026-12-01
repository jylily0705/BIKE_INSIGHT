
from ucimlrepo import fetch_ucirepo
import pandas as pd

# 서울시 자전거 대여량 데이터 가져오기
bike = fetch_ucirepo(id=560)

# 입력 데이터와 예측 대상 데이터 분리
X = bike.data.features
y = bike.data.targets

# 데이터 합치기
df = pd.concat([X, y], axis=1)

# CSV 파일로 저장
df.to_csv("data/SeoulBikeData.csv", index=False)

# 결과 확인
print("데이터 다운로드 완료!")
print("데이터 크기:", df.shape)
print(df.head())

