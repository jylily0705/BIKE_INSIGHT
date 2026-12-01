
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. 데이터 불러오기
df = pd.read_csv("data/SeoulBikeData.csv")

# 2. 체감온도 근사 계산
temperature = df["Temperature"]
humidity = df["Humidity"]
wind = df["Wind speed"]

vapor_pressure = (
    humidity / 100
    * 6.105
    * np.exp(17.27 * temperature / (237.7 + temperature))
)

df["Feels Like"] = temperature + 0.33 * vapor_pressure - 0.70 * wind - 4.0

# 3. 강수 여부 만들기
df["Rainy"] = (df["Rainfall"] > 0).astype(int)

# 4. 날짜에서 요일 추출하기
dates = pd.to_datetime(df["Date"], dayfirst=True)
df["Weekday"] = dates.dt.day_name()

# 5. 사용할 입력 변수 선택
X = df[
    [
        "Hour",
        "Temperature",
        "Humidity",
        "Feels Like",
        "Rainy",
        "Weekday",
        "Holiday",
        "Seasons"
    ]
].copy()

y = df["Rented Bike Count"]

print("사용하는 입력 변수:")
print(X.columns.tolist())

# 6. 시간 데이터 변환
X["Hour_sin"] = np.sin(2 * np.pi * X["Hour"] / 24)
X["Hour_cos"] = np.cos(2 * np.pi * X["Hour"] / 24)
X = X.drop(columns=["Hour"])

# 7. 문자 데이터 숫자로 변환
X = pd.get_dummies(
    X,
    columns=["Weekday", "Holiday", "Seasons"]
)

# 8. 학습용 데이터와 테스트용 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 9. 기본 모델 비교
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"\n모델: {name}")
    print(f"R2 점수: {r2_score(y_test, predictions):.4f}")
    print(f"MAE: {mean_absolute_error(y_test, predictions):.2f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, predictions)):.2f}")

# 10. Random Forest와 Extra Trees 설정 최적화
params = {
    "n_estimators": [200, 300, 500],
    "max_depth": [None, 15, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 3],
    "max_features": [0.7, 1.0]
}

best_models = {}

for name, estimator in [
    ("Random Forest", RandomForestRegressor(random_state=42, n_jobs=1)),
    ("Extra Trees", ExtraTreesRegressor(random_state=42, n_jobs=1))
]:
    search = RandomizedSearchCV(
        estimator,
        params,
        n_iter=20,
        cv=3,
        scoring="r2",
        random_state=42,
        n_jobs=-1
    )

    search.fit(X_train, y_train)
    best_models[name] = search.best_estimator_

# 11. 최종 모델 비교
best_model = None
best_score = -999
best_name = ""

for name, model in best_models.items():
    predictions = model.predict(X_test)
    score = r2_score(y_test, predictions)

    print(f"\n모델: {name}")
    print(f"R2 점수: {score:.4f}")
    print(f"MAE: {mean_absolute_error(y_test, predictions):.2f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, predictions)):.2f}")

    if score > best_score:
        best_score = score
        best_model = model
        best_name = name

# 12. 최종 모델 저장
joblib.dump(
    {
        "model": best_model,
        "features": list(X.columns)
    },
    "model.joblib"
)

print("\n===== 최종 결과 =====")
print("선택된 모델:", best_name)
print(f"최종 R2 점수: {best_score:.4f}")
print("사용 변수 개수:", len(X.columns))
print("모델 저장 완료!")
