import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model

st.set_page_config(page_title="手机价格分类预测系统", page_icon="📱", layout="wide")

@st.cache_resource
def load_trained_model():
    try:
        model = load_model('models/phone_price_model.keras')
        return model
    except Exception as e:
        st.error(f"加载模型失败: {e}")
        return None

@st.cache_resource
def load_scaler():
    try:
        scaler = joblib.load('models/scaler.pkl')
        return scaler
    except Exception as e:
        st.error(f"加载标准化器失败: {e}")
        return None

@st.cache_resource
def load_evaluation_data():
    try:
        eval_data = joblib.load('models/evaluation_data.pkl')
        return eval_data
    except Exception as e:
        st.error(f"加载评估数据失败: {e}")
        return None

def main():
    st.title("📱 手机价格分类预测系统")
    st.markdown("---")
    
    model = load_trained_model()
    scaler = load_scaler()
    eval_data = load_evaluation_data()
    
    if model is None or scaler is None or eval_data is None:
        st.error("请先运行 train_model.py 训练模型！")
        return
    
    tab1, tab2 = st.tabs(["📊 模型评估", "🔮 实时预测"])
    
    with tab1:
        st.header("模型评估结果")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("测试集准确率")
            accuracy = eval_data['accuracy']
            st.metric(label="准确率", value=f"{accuracy:.2%}")
            
            st.subheader("价格档次分布")
            y_test = eval_data['y_test']
            y_pred_classes = eval_data['y_pred_classes']
            
            fig, ax = plt.subplots(figsize=(8, 4))
            price_range_names = ['0 (低价)', '1 (中价)', '2 (高价)', '3 (旗舰)']
            test_counts = pd.Series(y_test).value_counts().sort_index()
            pred_counts = pd.Series(y_pred_classes).value_counts().sort_index()
            
            x = np.arange(4)
            width = 0.35
            
            ax.bar(x - width/2, test_counts, width, label='实际值', alpha=0.8)
            ax.bar(x + width/2, pred_counts, width, label='预测值', alpha=0.8)
            
            ax.set_xlabel('价格档次')
            ax.set_ylabel('数量')
            ax.set_title('测试集价格档次分布')
            ax.set_xticks(x)
            ax.set_xticklabels(price_range_names)
            ax.legend()
            
            st.pyplot(fig)
        
        with col2:
            st.subheader("混淆矩阵热力图")
            
            cm = eval_data['confusion_matrix']
            
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(
                cm, 
                annot=True, 
                fmt='d',
                cmap='Blues',
                xticklabels=price_range_names,
                yticklabels=price_range_names,
                ax=ax
            )
            ax.set_xlabel('预测值')
            ax.set_ylabel('实际值')
            ax.set_title('混淆矩阵')
            
            st.pyplot(fig)
        
        st.subheader("各档次分类准确率")
        for i in range(4):
            true_positives = cm[i, i]
            total = cm[i, :].sum()
            precision = cm[i, i] / cm[:, i].sum() if cm[:, i].sum() > 0 else 0
            recall = true_positives / total if total > 0 else 0
            
            st.markdown(f"**档次 {i} ({price_range_names[i]})**")
            col_p, col_r = st.columns(2)
            col_p.metric("精确率", f"{precision:.2%}")
            col_r.metric("召回率", f"{recall:.2%}")
    
    with tab2:
        st.header("实时价格预测")
        st.write("请输入手机参数，系统将预测其价格档次。")
        
        col1, col2 = st.columns(2)
        
        with col1:
            battery = st.slider(
                "电池容量 (mAh)",
                min_value=2000,
                max_value=7000,
                value=4000,
                step=100,
                help="手机电池容量，单位为毫安时"
            )
            
            ram = st.selectbox(
                "内存 (GB)",
                options=[2, 3, 4, 6, 8, 12, 16],
                index=3,
                help="手机运行内存大小"
            )
            
            storage = st.selectbox(
                "存储容量 (GB)",
                options=[16, 32, 64, 128, 256, 512, 1024],
                index=3,
                help="手机内置存储容量"
            )
            
            camera = st.slider(
                "摄像头像素 (MP)",
                min_value=8.0,
                max_value=108.0,
                value=48.0,
                step=1.0,
                help="主摄像头像素数"
            )
        
        with col2:
            screen_size = st.slider(
                "屏幕尺寸 (英寸)",
                min_value=5.0,
                max_value=7.0,
                value=6.2,
                step=0.1,
                help="手机屏幕对角线尺寸"
            )
            
            cores = st.selectbox(
                "处理器核心数",
                options=[4, 6, 8, 12],
                index=2,
                help="CPU核心数量"
            )
            
            weight = st.slider(
                "手机重量 (g)",
                min_value=130,
                max_value=250,
                value=180,
                step=1,
                help="手机机身重量"
            )
            
            years_old = st.selectbox(
                "发布年限",
                options=[0, 1, 2, 3, 4],
                index=0,
                help="手机已发布年数，0表示最新发布"
            )
        
        st.markdown("---")
        
        predict_button = st.button("🔮 预测价格档次", use_container_width=True)
        
        if predict_button:
            input_data = np.array([[
                battery,
                ram,
                storage,
                camera,
                screen_size,
                cores,
                weight,
                years_old
            ]])
            
            input_scaled = scaler.transform(input_data)
            
            prediction = model.predict(input_scaled, verbose=0)
            predicted_class = np.argmax(prediction, axis=1)[0]
            confidence = prediction[0][predicted_class]
            
            price_range_descriptions = {
                0: "💵 低价手机 (1000元以下)",
                1: "💰 中价手机 (1000-2500元)",
                2: "💎 高价手机 (2500-4500元)",
                3: "👑 旗舰手机 (4500元以上)"
            }
            
            st.markdown("### 预测结果")
            st.success(f"**预测价格档次: {predicted_class}**")
            st.info(price_range_descriptions[predicted_class])
            st.metric(label="置信度", value=f"{confidence:.2%}")
            
            st.markdown("### 各档次概率分布")
            fig, ax = plt.subplots(figsize=(8, 4))
            
            probabilities = prediction[0]
            bars = ax.bar(
                [f'档次 {i}' for i in range(4)],
                probabilities,
                color=['#FF9999', '#FFCC99', '#99CCFF', '#99FF99'],
                edgecolor='black'
            )
            
            for bar, prob in zip(bars, probabilities):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    f'{prob:.1%}',
                    ha='center',
                    va='bottom',
                    fontweight='bold'
                )
            
            ax.set_ylim(0, 1.1)
            ax.set_ylabel('概率')
            ax.set_title('各价格档次预测概率')
            
            st.pyplot(fig)
            
            st.markdown("---")
            st.markdown("### 您输入的参数")
            input_df = pd.DataFrame({
                '参数': [
                    '电池容量', '内存', '存储容量', '摄像头像素',
                    '屏幕尺寸', '处理器核心数', '手机重量', '发布年限'
                ],
                '值': [
                    f'{battery} mAh', f'{ram} GB', f'{storage} GB', f'{camera} MP',
                    f'{screen_size} 英寸', f'{cores} 核', f'{weight} g', f'{years_old} 年'
                ]
            })
            st.table(input_df)

if __name__ == '__main__':
    main()
