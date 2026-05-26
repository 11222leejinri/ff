import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# 페이지 설정
# -------------------------------
st.set_page_config(
    page_title="AI 당뇨 예측 시스템",
    page_icon="💉",
    layout="wide"
)

# -------------------------------
# CSS 스타일
# -------------------------------
st.markdown("""
<style>

/* 배경 */
.stApp {
    background:
    linear-gradient(
        rgba(240,248,255,0.90),
        rgba(240,248,255,0.90)
    ),
    url("https://images.unsplash.com/photo-1576091160550-2173dba999ef?auto=format&fit=crop&w=1920&q=80");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

/* 제목 */
.main-title {
    text-align: center;
    font-size: 48px;
    font-weight: bold;
    color: #1976D2;
    margin-top: 10px;
}

.subtitle {
    text-align: center;
    color: #555;
    font-size: 18px;
    margin-bottom: 30px;
}

/* 카드 */
.card {
    background: rgba(255,255,255,0.88);
    padding: 30px;
    border-radius: 25px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.15);
}

/* 버튼 */
.stButton > button {
    width: 100%;
    height: 60px;
    border-radius: 18px;
    border: none;
    font-size: 22px;
    font-weight: bold;
    background: linear-gradient(
        90deg,
        #42A5F5,
        #1E88E5
    );
    color: white;
    transition: 0.3s;
}

.stButton > button:hover {
    transform: scale(1.02);
}

/* 슬라이더 */
.stSlider label {
    font-size: 18px;
    font-weight: 600;
}

/* Metric */
[data-testid="stMetricValue"] {
    font-size: 45px;
    color: #1976D2;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# 모델 불러오기
# -------------------------------
model = joblib.load("f_model.pkl")
scaler = joblib.load("f_scaler.pkl")

# 컬럼 순서
feature_columns = [
    '임신횟수', '혈당수치', '혈압', '피부두께',
    '인슐린수치', '체질량지수', '당뇨유전위험도', '나이',
    'BMI_구간', '나이_구간', '임신여부',
    '증상점수', '생활위험', '혈당BMI',
    '혈당인슐린', '건강취약', '고령'
]

# -------------------------------
# 제목
# -------------------------------
st.markdown(
    '<div class="main-title">💉 AI 당뇨 예측 시스템</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">건강 정보를 입력하면 당뇨 위험도를 예측합니다.</div>',
    unsafe_allow_html=True
)

st.markdown('<div class="card">', unsafe_allow_html=True)

# -------------------------------
# 슬라이더 입력 UI
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    preg = st.slider("임신 횟수", 0, 20, 0)
    glucose = st.slider("혈당수치", 0.0, 300.0, 100.0)
    bp = st.slider("혈압", 0.0, 200.0, 70.0)
    skin = st.slider("피부두께", 0.0, 100.0, 20.0)

with col2:
    insulin = st.slider("인슐린수치", 0.0, 900.0, 80.0)
    bmi = st.slider("체질량지수 (BMI)", 0.0, 60.0, 25.0)
    dpf = st.slider("당뇨 유전 위험도", 0.0, 3.0, 0.5)
    age = st.slider("나이", 0, 100, 30)

# -------------------------------
# 예측 버튼
# -------------------------------
if st.button("🔍 당뇨 위험 예측하기"):

    # 입력 데이터 생성
    input_data = pd.DataFrame(
        [[
            preg,
            glucose,
            bp,
            skin,
            insulin,
            bmi,
            dpf,
            age
        ]],
        columns=[
            '임신횟수',
            '혈당수치',
            '혈압',
            '피부두께',
            '인슐린수치',
            '체질량지수',
            '당뇨유전위험도',
            '나이'
        ]
    )

    # -------------------------------
    # Feature Engineering
    # -------------------------------
    input_data['BMI_구간'] = pd.cut(
        input_data['체질량지수'],
        bins=[0, 18.5, 25, 30, 100],
        labels=[0,1,2,3]
    ).fillna(0).astype(int)

    input_data['나이_구간'] = pd.cut(
        input_data['나이'],
        bins=[20,30,40,50,100],
        labels=[0,1,2,3]
    ).fillna(0).astype(int)

    input_data['임신여부'] = (
        input_data['임신횟수'] > 0
    ).astype(int)

    input_data['증상점수'] = input_data[
        ['혈당수치','혈압','피부두께',
         '인슐린수치','체질량지수']
    ].sum(axis=1)

    input_data['생활위험'] = (
        input_data['체질량지수']
        + input_data['당뇨유전위험도']
    )

    input_data['혈당BMI'] = (
        input_data['혈당수치']
        * input_data['체질량지수']
    )

    input_data['혈당인슐린'] = (
        input_data['혈당수치']
        + input_data['인슐린수치']
    )

    input_data['건강취약'] = (
        input_data['당뇨유전위험도']
        + input_data['체질량지수']
    )

    input_data['고령'] = (
        input_data['나이'] >= 60
    ).astype(int)

    # 컬럼 순서 맞추기
    input_data = input_data[
        feature_columns
    ]

    # 스케일링
    input_scaled = scaler.transform(
        input_data
    )

    # 예측 (Regressor용)
    predicted = model.predict(
        input_scaled
    )

    # 0~100 위험도로 변환
    diabetes_prob = predicted[0] * 100

    # 범위 제한
    diabetes_prob = max(
        0,
        min(diabetes_prob, 100)
    )

    st.markdown("---")
    st.subheader("📊 예측 결과")

    st.metric(
        "당뇨 위험도",
        f"{diabetes_prob:.1f}%"
    )

    st.progress(
        int(diabetes_prob)
    )

    # 위험도 판정
    if diabetes_prob >= 70:
        st.error(
            "🚨 당뇨 위험이 매우 높습니다."
        )

    elif diabetes_prob >= 50:
        st.warning(
            "⚠️ 당뇨 위험 가능성이 있습니다."
        )

    else:
        st.success(
            "✅ 정상 범위로 예측됩니다."
        )

st.markdown(
    '</div>',
    unsafe_allow_html=True
)