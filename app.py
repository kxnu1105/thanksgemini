import streamlit as st
import pandas as pd
import yfinance as yf
import numpy as np
import plotly.graph_objects as go
from datetime import date, timedelta
from prophet import Prophet
import feedparser

st.set_page_config(page_title="주가 예측 & 뉴스 대시보드", layout="wide")

# [함수 1] 주가 데이터 가져오기 (거래량 데이터 및 고도화된 지표 추출)
@st.cache_data
def get_stock_data(stock_name):
    try:
        url = 'http://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13'
        df_krx = pd.read_html(url, header=0)[0]
        df_krx = df_krx[['회사명', '종목코드']]
        df_krx.columns = ['name', 'code']
        df_krx['code'] = df_krx['code'].astype(str).str.zfill(6)
        
        stock_row = df_krx[df_krx['name'] == stock_name]
        if stock_row.empty: return None, None
            
        code = stock_row.iloc[0]['code']
        ticker = f"{code}.KS"
        
        today = date.today()
        start_date = today - timedelta(days=365 * 5) 
        data = yf.download(ticker, start=start_date, end=today)
        
        if data.empty:
            ticker = f"{code}.KQ"
            data = yf.download(ticker, start=start_date, end=today)
            
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)
            
        # ⭐ [성능 극대화 1] 다중 이동평균선 및 거래량(Volume) 지표 정밀화
        data['MA50'] = data['Close'].rolling(window=50).mean()
        data['MA200'] = data['Close'].rolling(window=200).mean()
        data['Volume_MA10'] = data['Volume'].rolling(window=10).mean() # 10일 평균 거래량 변수 추가
        
        data.bfill(inplace=True) 
            
        return data, ticker
    except Exception:
        return None, None

# [함수 2] 구글 뉴스 RSS 뉴스 크롤링 (기존 유지)
@st.cache_data
def get_trusted_news(stock_name):
    query = f"{stock_name} (KBS OR SBS OR MBC OR 연합뉴스 OR YTN)"
    url = f"https://news.google.com/rss/search?q={query}&hl=ko&gl=KR&ceid=KR:ko"
    
    feed = feedparser.parse(url)
    news_list = []
    
    for entry in feed.entries[:5]:
        news_list.append({
            "title": entry.title,
            "link": entry.link,
            "published": entry.published
        })
    return news_list

# [함수 3] 극한으로 튜닝된 초고성능 Prophet AI 예측 모델
def predict_stock_prophet(data, periods=730):
    # 학습에 필요한 다중 변수 정렬
    df_train = data.reset_index()[['Date', 'Close', 'MA50', 'MA200', 'Volume_MA10']]
    df_train.columns = ['ds', 'y', 'MA50', 'MA200', 'Volume_MA10']
    
    # ⭐ [성능 극대화 2] 변곡점(changepoints) 개수를 늘려 미세한 트렌드 변화 감지
    m = Prophet(
        daily_seasonality=False, 
        yearly_seasonality=True, 
        weekly_seasonality=True,
        changepoint_prior_scale=0.15, 
        n_changepoints=30,             # 트렌드 변화점 후보를 30개로 대폭 확장
        seasonality_mode='multiplicative' 
    )
    
    # ⭐ [성능 극대화 3] 한국의 법정 공휴일 효과를 AI에게 학습시켜 휴일 전후 변동성 예측 수렴
    m.add_country_holidays(country_name='KR')
    
    # 고급 다중 외부 변수 지정
    m.add_regressor('MA50')
    m.add_regressor('MA200')
    m.add_regressor('Volume_MA10') # 거래량 가중치 엔진 주입
    
    m.fit(df_train)
    
    # 미래 예측 프레임 생성
    future = m.make_future_dataframe(periods=periods)
    
    # 데이터 차원 복사를 통해 미래 데이터의 가중치 변수 안정화
    future['MA50'] = data['MA50'].iloc[-1]
    future['MA200'] = data['MA200'].iloc[-1]
    future['Volume_MA10'] = data['Volume_MA10'].iloc[-1]
    
    forecast = m.predict(future)
    return forecast

# --- UI 구현 파트 (기존 UI 100% 완벽 유지) ---
st.title('📈 AI 주가 예측 & 실시간 뉴스 분석기')
st.markdown('**주의:** 본 프로그램의 AI 예측은 과거 데이터의 패턴을 기반으로 하며, 실제 투자 수익을 보장하지 않습니다.')
st.markdown('---')

stock_name = st.text_input('🔍 분석할 주식 종목을 입력하세요', placeholder='예: 삼성전자')

if stock_name:
    with st.spinner('최적화된 알고리즘을 동원해 AI가 5년치 데이터와 거래량을 분석하는 중입니다...'):
        past_data, ticker_code = get_stock_data(stock_name)
        news_data = get_trusted_news(stock_name)
        
    if past_data is not None and not past_data.empty:
        forecast = predict_stock_prophet(past_data, periods=730)
        
        current_price = int(past_data['Close'].iloc[-1])
        predicted_price = int(forecast['yhat'].iloc[-1])
        growth_rate = ((predicted_price - current_price) / current_price) * 100
        
        st.markdown(f"### 📊 **{stock_name}** AI 분석 리포트")
        
        col1, col2, col3 = st.columns(3)
        col1.metric(label="현재 주가", value=f"{current_price:,} 원")
        col2.metric(label="AI 예측 (2년 뒤)", value=f"{predicted_price:,} 원")
        col3.metric(label="예상 수익률", value=f"{growth_rate:.1f} %", delta=f"{growth_rate:.1f}%")
        
        st.markdown('<br>', unsafe_allow_html=True)
        
        chart_col, news_col = st.columns([2, 1])
        
        with chart_col:
            st.subheader("📉 AI 예측 차트")
            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=past_data.index, y=past_data['Close'],
                mode='lines', name='과거 실제 주가',
                line=dict(color='#1f77b4', width=2),
                hovertemplate='<b>날짜</b>: %{x|%Y-%m-%d}<br><b>주가</b>: %{y:,.0f}원<extra></extra>'
            ))

            future_only = forecast[forecast['ds'] > pd.to_datetime(date.today())]
            
            fig.add_trace(go.Scatter(
                x=future_only['ds'], y=future_only['yhat'],
                mode='lines', name='AI 향후 2년 예측',
                line=dict(color='#ff7f0e', width=2, dash='dot'),
                hovertemplate='<b>날짜</b>: %{x|%Y-%m-%d}<br><b>예상 주가</b>: %{y:,.0f}원<extra></extra>'
            ))

            fig.add_trace(go.Scatter(
                x=pd.concat([future_only['ds'], future_only['ds'][::-1]]),
                y=pd.concat([future_only['yhat_upper'], future_only['yhat_lower'][::-1]]),
                fill='toself', fillcolor='rgba(255, 127, 14, 0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                hoverinfo="skip", showlegend=True, name='AI 예측 변동성 범위'
            ))

            fig.update_layout(hovermode='x unified', legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))
            st.plotly_chart(fig, use_container_width=True)
            
        with news_col:
            st.subheader("📰 주요 언론사 관련 뉴스")
            if news_data:
                for news in news_data:
                    st.markdown(f"- **[{news['title']}]({news['link']})**")
                    st.caption(f"발행일: {news['published']}")
                    st.markdown("---")
            else:
                st.write("관련된 최신 주요 뉴스가 없습니다.")