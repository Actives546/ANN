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

def validate_input(feature_name, value, min_val, max_val):
    warnings = []
    if value < min_val:
        warnings.append(f"⚠️ {feature_name} ({value}) 低于训练数据范围 [{min_val}, {max_val}]，预测结果可能不准确")
    elif value > max_val:
        warnings.append(f"⚠️ {feature_name} ({value}) 高于训练数据范围 [{min_val}, {max_val}]，预测结果可能不准确")
    return warnings

def main():
    st.title("📱 手机价格分类预测系统")
    st.markdown("---")
    
    model = load_trained_model()
    scaler = load_scaler()
    eval_data = load_evaluation_data()
    
    if model is None or scaler is None or eval_data is None:
        st.error("请先运行 train_model.py 训练模型！")
        return
    
    feature_ranges = eval_data.get('feature_ranges', {
        'battery': (2000, 7000),
        'ram': (2, 16),
        'storage': (16, 1024),
        'camera': (8, 108),
        'screen_size': (5.0, 7.0),
        'cores': (4, 12),
        'weight': (130, 250),
        'years_old': (0, 4)
    })
    
    training_history = eval_data.get('training_history', None)
    
    tab1, tab2, tab3 = st.tabs(["📊 模型评估", "📈 训练历史", "🔮 实时预测"])
    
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
        st.header("训练历史")
        
        if training_history is None:
            st.warning("未找到训练历史数据，请重新运行 train_model.py")
        else:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("准确率曲线")
                fig, ax = plt.subplots(figsize=(8, 5))
                
                epochs = range(1, len(training_history['accuracy']) + 1)
                ax.plot(epochs, training_history['accuracy'], 'b-', label='训练准确率', linewidth=2)
                ax.plot(epochs, training_history['val_accuracy'], 'r-', label='验证准确率', linewidth=2)
                
                ax.set_xlabel('Epoch (轮次)')
                ax.set_ylabel('准确率')
                ax.set_title('训练与验证准确率')
                ax.legend()
                ax.grid(True, alpha=0.3)
                
                st.pyplot(fig)
            
            with col2:
                st.subheader("损失值曲线")
                fig, ax = plt.subplots(figsize=(8, 5))
                
                ax.plot(epochs, training_history['loss'], 'b-', label='训练损失', linewidth=2)
                ax.plot(epochs, training_history['val_loss'], 'r-', label='验证损失', linewidth=2)
                
                ax.set_xlabel('Epoch (轮次)')
                ax.set_ylabel('损失值')
                ax.set_title('训练与验证损失')
                ax.legend()
                ax.grid(True, alpha=0.3)
                
                st.pyplot(fig)
            
            st.subheader("训练统计数据")
            col_stats1, col_stats2, col_stats3, col_stats4 = st.columns(4)
            
            final_train_acc = training_history['accuracy'][-1]
            final_val_acc = training_history['val_accuracy'][-1]
            final_train_loss = training_history['loss'][-1]
            final_val_loss = training_history['val_loss'][-1]
            
            col_stats1.metric("最终训练准确率", f"{final_train_acc:.2%}")
            col_stats2.metric("最终验证准确率", f"{final_val_acc:.2%}")
            col_stats3.metric("最终训练损失", f"{final_train_loss:.4f}")
            col_stats4.metric("最终验证损失", f"{final_val_loss:.4f}")
            
            st.markdown("---")
            st.subheader("详细训练数据")
            
            history_df = pd.DataFrame({
                'Epoch': epochs,
                '训练准确率': training_history['accuracy'],
                '验证准确率': training_history['val_accuracy'],
                '训练损失': training_history['loss'],
                '验证损失': training_history['val_loss']
            })
            
            st.dataframe(
                history_df.style.format({
                    '训练准确率': '{:.2%}',
                    '验证准确率': '{:.2%}',
                    '训练损失': '{:.4f}',
                    '验证损失': '{:.4f}'
                }),
                use_container_width=True
            )
    
    with tab3:
        st.header("实时价格预测")
        st.write("请输入手机参数，系统将预测其价格档次。")
        st.info(f"💡 提示：训练数据范围：电池 {feature_ranges['battery']} mAh，内存 {feature_ranges['ram']} GB，存储 {feature_ranges['storage']} GB，摄像头 {feature_ranges['camera']} MP，屏幕 {feature_ranges['screen_size']} 英寸，核心数 {feature_ranges['cores']}，重量 {feature_ranges['weight']} g，发布年限 {feature_ranges['years_old']} 年")
        
        col1, col2 = st.columns(2)
        
        all_warnings = []
        
        with col1:
            battery = st.number_input(
                "电池容量 (mAh)",
                min_value=0.0,
                value=4000.0,
                step=100.0,
                help=f"手机电池容量，单位为毫安时。训练数据范围: {feature_ranges['battery']}"
            )
            all_warnings.extend(validate_input("电池容量", battery, feature_ranges['battery'][0], feature_ranges['battery'][1]))
            
            ram = st.number_input(
                "内存 (GB)",
                min_value=0.0,
                value=6.0,
                step=1.0,
                help=f"手机运行内存大小。训练数据范围: {feature_ranges['ram']}"
            )
            all_warnings.extend(validate_input("内存", ram, feature_ranges['ram'][0], feature_ranges['ram'][1]))
            
            storage = st.number_input(
                "存储容量 (GB)",
                min_value=0.0,
                value=128.0,
                step=16.0,
                help=f"手机内置存储容量。训练数据范围: {feature_ranges['storage']}"
            )
            all_warnings.extend(validate_input("存储容量", storage, feature_ranges['storage'][0], feature_ranges['storage'][1]))
            
            camera = st.number_input(
                "摄像头像素 (MP)",
                min_value=0.0,
                value=48.0,
                step=1.0,
                help=f"主摄像头像素数。训练数据范围: {feature_ranges['camera']}"
            )
            all_warnings.extend(validate_input("摄像头像素", camera, feature_ranges['camera'][0], feature_ranges['camera'][1]))
        
        with col2:
            screen_size = st.number_input(
                "屏幕尺寸 (英寸)",
                min_value=0.0,
                value=6.2,
                step=0.1,
                help=f"手机屏幕对角线尺寸。训练数据范围: {feature_ranges['screen_size']}"
            )
            all_warnings.extend(validate_input("屏幕尺寸", screen_size, feature_ranges['screen_size'][0], feature_ranges['screen_size'][1]))
            
            cores = st.number_input(
                "处理器核心数",
                min_value=0.0,
                value=8.0,
                step=1.0,
                help=f"CPU核心数量。训练数据范围: {feature_ranges['cores']}"
            )
            all_warnings.extend(validate_input("处理器核心数", cores, feature_ranges['cores'][0], feature_ranges['cores'][1]))
            
            weight = st.number_input(
                "手机重量 (g)",
                min_value=0.0,
                value=180.0,
                step=1.0,
                help=f"手机机身重量。训练数据范围: {feature_ranges['weight']}"
            )
            all_warnings.extend(validate_input("手机重量", weight, feature_ranges['weight'][0], feature_ranges['weight'][1]))
            
            years_old = st.number_input(
                "发布年限",
                min_value=0.0,
                value=0.0,
                step=1.0,
                help=f"手机已发布年数，0表示最新发布。训练数据范围: {feature_ranges['years_old']}"
            )
            all_warnings.extend(validate_input("发布年限", years_old, feature_ranges['years_old'][0], feature_ranges['years_old'][1]))
        
        if all_warnings:
            st.markdown("---")
            st.warning("⚠️ 以下参数超出训练数据范围：")
            for warning in all_warnings:
                st.write(warning)
        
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
