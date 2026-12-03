import re

import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title='Цена авто', layout='wide')


@st.cache_data
def load_data():
    df = pd.read_csv('cars_train.csv')
    df = df.drop_duplicates(subset=[c for c in df.columns if c != 'selling_price'], keep='first').reset_index(drop=True)
    for col in ['mileage', 'engine', 'max_power']:
        df[col] = df[col].str.extract(r'([\d.]+)')[0].astype(float)

    def pt(x):
        if pd.isna(x):
            return pd.Series([np.nan, np.nan])
        x = str(x)
        t = float(re.match(r'[\d.,]+', x).group(0).replace(',', ''))
        if 'kgm' in x.lower():
            t *= 9.80665
        rpm = None
        m = re.search(r'@|at', x)
        if m:
            rpm = int(re.search(r'[\d,]+', x[m.end():]).group(0).replace(',', ''))
        return pd.Series([t, rpm])

    df[['torque', 'max_torque_rpm']] = df['torque'].apply(pt)
    fill = ['mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 'seats']
    df['max_power'] = df['max_power'].replace(0, np.nan)
    df[fill] = df[fill].fillna(df[fill].median())
    df[['engine', 'seats']] = df[['engine', 'seats']].astype(int)
    return df


@st.cache_resource
def load_model():
    with open('model.pickle', 'rb') as f:
        return pickle.load(f)


def predict_obj(o):
    X = o.copy()
    X['name'] = X['name'].str.split().str[0]
    X['model'] = o['name'].str.split().str[1]
    X['hp_per_liter'] = X['max_power'] / X['engine']
    X['year_sq'] = X['year'] ** 2
    for col in art['cat_cols']:
        X[col] = X[col].astype('category').cat.set_categories(art['cat_levels'][col])
    ohe = pd.get_dummies(X, columns=art['cat_cols'], drop_first=True)
    dummy_cols = [c for c in art['feature_columns'] if c not in art['num_cols']]
    ohe = ohe.reindex(columns=dummy_cols, fill_value=0)
    out = ohe.copy()
    out[art['num_cols']] = art['scaler'].transform(X[art['num_cols']])
    return float(art['model'].predict(out[art['feature_columns']])[0])


df = load_data()
art = load_model()

tab_eda, tab_price, tab_coef = st.tabs(['EDA', 'Предсказание', 'Коэффициенты модели'])

with tab_eda:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('Распределение цены')
        fig, ax = plt.subplots()
        ax.hist(df['selling_price'], bins=50, color='#4C72B0')
        ax.set_xlabel('selling_price')
        ax.set_ylabel('частота')
        st.pyplot(fig)
    with c2:
        st.subheader('Цена от года выпуска')
        fig, ax = plt.subplots()
        ax.scatter(df['year'], df['selling_price'], s=4, alpha=0.3)
        ax.set_xlabel('year')
        ax.set_ylabel('selling_price')
        st.pyplot(fig)
    brand = df['name'].str.split().str[0]
    top10 = brand.value_counts().head(10).index
    d = df[brand.isin(top10)].copy()
    d['brand'] = brand[brand.isin(top10)]
    st.subheader('Цена по брендам (топ-10)')
    fig, ax = plt.subplots(figsize=(10, 4))
    d.boxplot(column='selling_price', by='brand', ax=ax)
    plt.xticks(rotation=30)
    st.pyplot(fig)

with tab_price:
    st.subheader('Параметры машины')
    c1, c2, c3 = st.columns(3)
    with c1:
        name = st.text_input('Название (бренд + модель)', value='Maruti Swift')
        year = st.number_input('Год выпуска', 1983, 2020, value=2015)
        km_driven = st.number_input('Пробег km_driven, км', 0, 300000, value=70000, step=1000)
        mileage = st.number_input('Расход топлива, км/л', 0.0, 60.0, value=19.4, step=0.1)
    with c2:
        fuel = st.selectbox('Топливо', ['Diesel', 'Petrol', 'LPG', 'CNG'], index=1)
        seller_type = st.selectbox('Тип продавца', ['Individual', 'Dealer', 'Trustmark Dealer'], index=1)
        transmission = st.selectbox('Коробка передач', ['Manual', 'Automatic'], index=0)
        owner = st.selectbox('Собственник', ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car'], index=0)
    with c3:
        engine = st.number_input('Объём двигателя, CC', 500, 7000, value=1248, step=10)
        max_power = st.number_input('Мощность, bhp', 0.0, 1000.0, value=82.0, step=0.5)
        torque = st.number_input('Крутящий момент, Нм', 0.0, 2000.0, value=160.0, step=5.0)
        max_torque_rpm = st.number_input('Обороты макс. момента, rpm', 1000, 8000, value=2000, step=50)
        seats = st.number_input('Число мест', 2, 14, value=5)
    o = pd.DataFrame([dict(
        name=name, year=int(year), km_driven=int(km_driven), fuel=fuel, seller_type=seller_type,
        transmission=transmission, owner=owner, mileage=float(mileage), engine=int(engine),
        max_power=float(max_power), torque=float(torque), max_torque_rpm=int(max_torque_rpm),
        seats=int(seats))])
    price = predict_obj(o)
    st.subheader('Прогноз')
    st.markdown(f'**Предсказанная цена: {price:,.0f}**')
    st.caption(f"Для сравнения: медиана цены в обучающей выборке — {df['selling_price'].median():,.0f}. "
               'Бренды и модели, которых не было в трейне, кодируются нулями, поэтому прогноз смещается к базовой категории.')

with tab_coef:
    st.subheader('Топ-20 коэффициентов по модулю')
    coefs = pd.DataFrame({'признак': art['feature_columns'], 'коэффициент': art['model'].coef_})
    order = coefs['коэффициент'].abs().sort_values(ascending=False).index[:20]
    st.bar_chart(coefs.loc[order].set_index('признак'), horizontal=True)
    st.subheader('Коэффициенты числовых признаков')
    st.dataframe(coefs[coefs['признак'].isin(art['num_cols'])].set_index('признак'))
    st.caption(f"intercept = {art['model'].intercept_:,.0f}")
