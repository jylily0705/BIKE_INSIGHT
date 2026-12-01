
import pandas as pd
import numpy as np
import joblib

# 저장된 모델 불러오기
saved_data = joblib.load("model.joblib")
model = saved_data["model"]
features = saved_data["features"]

# 요일과 계절 변환
weekday_dict = {
    "월요일": "Monday",
    "화요일": "Tuesday",
    "수요일": "Wednesday",
    "목요일": "Thursday",
    "금요일": "Friday",
    "토요일": "Saturday",
    "일요일": "Sunday"
}

season_dict = {
    "봄": "Spring",
    "여름": "Summer",
    "가을": "Autumn",
    "겨울": "Winter"
}

# 모델 입력 데이터 생성
def make_prediction(data):
    df = pd.DataFrame([data])

    hour = df["Hour"].iloc[0]
    df["Hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df = df.drop(columns=["Hour"])

    df = pd.get_dummies(
        df,
        columns=["Weekday", "Holiday", "Seasons"]
    )

    df = df.reindex(columns=features, fill_value=0)

    result = model.predict(df)[0]
    return max(0, round(result))


# 날씨와 날짜 조건 입력
def get_conditions():
    temperature = float(input("기온(℃): "))
    humidity = float(input("습도(%): "))
    feels_like = float(input("체감온도(℃): "))

    rain = input("비가 오나요? (예/아니오): ")
    rainy = 1 if rain == "예" else 0

    print("\n요일을 선택하세요.")
    print("월요일 / 화요일 / 수요일 / 목요일")
    print("금요일 / 토요일 / 일요일")

    weekday = weekday_dict[input("요일: ")]

    holiday = input("공휴일인가요? (예/아니오): ")
    holiday = "Holiday" if holiday == "예" else "No Holiday"

    print("\n계절을 선택하세요.")
    print("봄 / 여름 / 가을 / 겨울")

    season = season_dict[input("계절: ")]

    return {
        "Temperature": temperature,
        "Humidity": humidity,
        "Feels Like": feels_like,
        "Rainy": rainy,
        "Weekday": weekday,
        "Holiday": holiday,
        "Seasons": season
    }


# 기능 1: 자전거 대여량 예측
def predict_bikes():
    print("\n===== 자전거 대여량 예측 =====")

    data = get_conditions()

    hour = int(input("\n예측할 시간(0~23): "))
    data["Hour"] = hour

    result = make_prediction(data)

    print("\n===== 예측 결과 =====")
    print(f"{hour}시 예상 자전거 대여량: {result}대")


# 메인 메뉴
if __name__ == "__main__":
    predict_bikes()
