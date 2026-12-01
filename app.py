
import pandas as pd
import numpy as np
import joblib

# 1. 저장된 모델 불러오기
saved_data = joblib.load("model.joblib")
model = saved_data["model"]
features = saved_data["features"]

# 2. 요일과 계절 변환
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

# 3. 모델에 입력할 데이터 만들기
def make_prediction(data):

    df = pd.DataFrame([data])

    # 시간 변환
    hour = df["Hour"].iloc[0]

    df["Hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * hour / 24)

    df = df.drop(columns=["Hour"])

    # 문자 데이터 숫자 변환
    df = pd.get_dummies(
        df,
        columns=["Weekday", "Holiday", "Seasons"]
    )

    # 학습 당시의 변수 순서와 동일하게 맞추기
    df = df.reindex(columns=features, fill_value=0)

    # 대여량 예측
    result = model.predict(df)[0]

    return max(0, round(result))


# 4. 날씨와 날짜 조건 입력받기
def get_conditions():

    temperature = float(input("기온(℃): "))
    humidity = float(input("습도(%): "))
    feels_like = float(input("체감온도(℃): "))

    rain = input("비가 오나요? (예/아니오): ")
    rainy = 1 if rain == "예" else 0

    print("\n요일을 선택하세요.")
    print("월요일 / 화요일 / 수요일 / 목요일")
    print("금요일 / 토요일 / 일요일")

    weekday = input("요일: ")
    weekday = weekday_dict[weekday]

    holiday = input("공휴일인가요? (예/아니오): ")
    holiday = "Holiday" if holiday == "예" else "No Holiday"

    print("\n계절을 선택하세요.")
    print("봄 / 여름 / 가을 / 겨울")

    season = input("계절: ")
    season = season_dict[season]

    return {
        "Temperature": temperature,
        "Humidity": humidity,
        "Feels Like": feels_like,
        "Rainy": rainy,
        "Weekday": weekday,
        "Holiday": holiday,
        "Seasons": season
    }


# 5. 기능 1: 대여량 예측
def predict_bikes():

    print("\n===== 자전거 대여량 예측 =====")

    data = get_conditions()

    hour = int(input("\n예측할 시간(0~23): "))
    data["Hour"] = hour

    result = make_prediction(data)

    print("\n===== 예측 결과 =====")
    print(f"{hour}시 예상 자전거 대여량: {result}대")


# 6. 기능 2: 시간대별 대여량 비교
def compare_hours():

    print("\n===== 시간대별 대여량 비교 =====")

    data = get_conditions()

    results = []

    for hour in range(24):
        data["Hour"] = hour
        prediction = make_prediction(data)

        results.append((hour, prediction))

    results.sort(key=lambda x: x[0])

    print("\n===== 시간별 예상 대여량 =====")

    for hour, count in results:
        print(f"{hour:02d}시 : {count}대")


# 7. 기능 3: 한산한 시간 추천
def recommend_quiet_time():

    print("\n===== 한산한 시간 추천 =====")

    data = get_conditions()

    results = []

    for hour in range(24):
        data["Hour"] = hour
        prediction = make_prediction(data)

        results.append((hour, prediction))

    quiet_hour, quiet_count = min(
        results,
        key=lambda x: x[1]
    )

    print("\n===== 추천 결과 =====")
    print(f"가장 한산할 것으로 예상되는 시간: {quiet_hour}시")
    print(f"예상 대여량: {quiet_count}대")


# 8. 메인 메뉴
while True:

    print("\n==============================")
    print("       BIKE INSIGHT")
    print("==============================")
    print("1. 자전거 대여량 예측")
    print("2. 시간대별 대여량 비교")
    print("3. 한산한 시간 추천")
    print("4. 프로그램 종료")

    choice = input("\n원하는 기능을 선택하세요: ")

    if choice == "1":
        predict_bikes()

    elif choice == "2":
        compare_hours()

    elif choice == "3":
        recommend_quiet_time()

    elif choice == "4":
        print("BIKE INSIGHT를 종료합니다.")
        break

    else:
        print("잘못된 선택입니다. 다시 입력해 주세요.")
