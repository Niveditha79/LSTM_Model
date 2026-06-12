# app.py
import streamlit as st
import tensorflow as tf
import numpy as np
import os

# 1. Page Configuration
st.set_page_config(
    page_title="Bio-Signal Diagnostic Dashboard",
    page_icon="⚡",
    layout="wide"
)

# 2. Light Theme CSS (Clinical / Scientific Interface)
st.markdown("""
    <style>
        /* Base page background */
        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }
        
        /* Force text legibility on input widgets and labels */
        .stWidgetLabel, label, p, .stSelectbox label, .stSlider label {
            color: #1e293b !important;
            font-weight: 600 !important;
        }
        
        /* Modern Gradient Title */
        .dashboard-header {
            background: linear-gradient(135deg, #0f766e 0%, #0284c7 50%, #4f46e5 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 2.6rem;
            font-weight: 800;
            margin: 0px 0px 5px 0px;
        }
        
        .dashboard-subtitle {
            color: #475569;
            font-size: 1.05rem;
            margin-bottom: 25px;
            font-weight: 500;
        }

        /* Container styling for cards */
        .card-container {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 22px;
            margin-bottom: 20px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05);
        }
        
        .status-badge {
            background-color: #f1f5f9;
            border-left: 4px solid #0284c7;
            padding: 10px 14px;
            border-radius: 6px;
            font-size: 0.9rem;
            color: #334155;
            margin-bottom: 15px;
            font-weight: 600;
        }

        /* Result Box */
        .pred-box {
            background-color: #ffffff;
            border-radius: 12px;
            padding: 24px;
            text-align: center;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05), 0 4px 6px -4px rgba(0, 0, 0, 0.05);
            border: 2px solid #e2e8f0;
            margin-bottom: 20px;
        }
        .pred-title {
            color: #64748b;
            text-transform: uppercase;
            font-size: 0.85rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            margin-bottom: 8px;
        }
        .pred-value {
            font-size: 2.2rem;
            font-weight: 800;
            margin-bottom: 8px;
        }
        .pred-conf {
            font-size: 1.1rem;
            font-weight: 700;
            color: #4f46e5;
        }
    </style>
""", unsafe_allow_html=True)

# 3. Reference mappings and standard values
CLASS_MAPPING = {
    'normal': '🟢 Normal Rhythm',
    'tachycardia': '🔴 Tachycardia (Fast)',
    'bradycardia': '🔵 Bradycardia (Slow)'
}
CLASS_COLORS = {
    'normal': '#10b981',      # Emerald Green
    'tachycardia': '#ef4444', # Coral Red
    'bradycardia': '#3b82f6'  # Sky Blue
}
CLASS_NAMES = list(CLASS_MAPPING.keys())

PRESETS = {
    "Custom Tuner": None,
    "Standard Normal (1.5 Hz)": [1.5, 0.08],
    "Standard Tachycardia (3.5 Hz)": [3.5, 0.08],
    "Standard Bradycardia (0.6 Hz)": [0.6, 0.08]
}

# 4. Model Loader
@st.cache_resource
def load_lstm_model():
    model_path = 'sequence_lstm_model.h5'
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    return None

model = load_lstm_model()

# 5. Header Layout
st.markdown('<div class="dashboard-header">⚡ Bio-Signal Diagnostic Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="dashboard-subtitle">Real-time Recurrent Neural Network Signal Analysis & Sequence Classifier</div>', unsafe_allow_html=True)

if model is None:
    st.error("🚨 **Classification Model Artifact Missing.** Please make sure to run 'model_training.py' to generate 'sequence_lstm_model.h5' in this directory.")
else:
    # Navigation tabs (Light design)
    tab_diagnostic, tab_batch, tab_metrics = st.tabs([
        "🔬 Live Diagnostics & Signal Tuner", 
        "📦 Batch Signal Explorer", 
        "📊 Model Architecture"
    ])

    # ------------------ TAB 1: LIVE DIAGNOSTICS ------------------
    with tab_diagnostic:
        col_controls, col_prediction = st.columns([1, 1], gap="large")

        with col_controls:
            st.markdown("<h3 style='color: #0f172a;'>Signal Configuration</h3>", unsafe_allow_html=True)
            st.write("Adjust the parameters to generate a synthetic wave or load preset templates:")
            
            preset_choice = st.selectbox(
                "Preset Configurations",
                options=list(PRESETS.keys())
            )
            
            defaults = PRESETS[preset_choice] if PRESETS[preset_choice] is not None else [1.5, 0.15]
            
            frequency = st.slider("Signal Target Frequency (Hz)", min_value=0.2, max_value=5.0, value=defaults[0], step=0.1)
            noise_level = st.slider("Environmental Noise Amplitude", min_value=0.0, max_value=0.6, value=defaults[1], step=0.02)
            
            # Synthesize wave data
            t = np.linspace(0, 10, 50)
            np.random.seed(42)  # Fixed seed for steady response during tuning
            generated_wave = np.sin(frequency * t) + np.random.normal(0, noise_level, 50)
            
            st.markdown("---")
            st.markdown("<h4 style='color: #0f172a;'>Active Waveform Plot</h4>", unsafe_allow_html=True)
            # Standard, high-contrast native line chart
            st.line_chart(generated_wave)

        with col_prediction:
            st.markdown("<h3 style='color: #0f172a;'>Neural Network Classification</h3>", unsafe_allow_html=True)
            
            # Run Inference
            sequence_input = np.expand_dims(np.expand_dims(generated_wave, axis=-1), axis=0)
            preds = model.predict(sequence_input)[0]
            best_match_idx = np.argmax(preds)
            label_name = CLASS_NAMES[best_match_idx]
            display_label = CLASS_MAPPING[label_name]
            confidence_score = preds[best_match_idx] * 100
            color_accent = CLASS_COLORS[label_name]

            # Output block formatted for light mode
            st.markdown(f"""
                <div class="pred-box" style="border-top: 5px solid {color_accent};">
                    <div class="pred-title">LSTM Model Decision</div>
                    <div class="pred-value" style="color: {color_accent};">{display_label}</div>
                    <div class="pred-conf">Prediction Certainty: {confidence_score:.2f}%</div>
                </div>
            """, unsafe_allow_html=True)
            
            st.markdown("<h5 style='color: #0f172a; margin-bottom: 5px;'>Probability Distribution</h5>", unsafe_allow_html=True)
            for i, score in enumerate(preds):
                class_tag = CLASS_MAPPING[CLASS_NAMES[i]]
                st.write(f"**{class_tag}**: {score*100:.1f}%")
                st.progress(float(score))

    # ------------------ TAB 2: BATCH EXPLORER ------------------
    with tab_batch:
        st.markdown("<h3 style='color: #0f172a;'>Cohort Waveform Generation</h3>", unsafe_allow_html=True)
        st.write("Synthesize an evaluation batch to inspect prediction performance across a population.")
        
        col_b1, col_b2 = st.columns([1, 2])
        with col_b1:
            size_per_class = st.number_input("Samples per class", min_value=5, max_value=150, value=30, step=5)
            generate_trigger = st.button("Generate Cohort Batch")
        
        if 'batch_data' not in st.session_state:
            st.session_state.batch_data = None
            st.session_state.batch_labels = None
            
        if generate_trigger:
            from model_training import generate_synthetic_sequences
            X_b, y_b = generate_synthetic_sequences(samples_per_class=size_per_class, length=50)
            st.session_state.batch_data = X_b
            st.session_state.batch_labels = y_b
            st.success(f"Successfully generated a test set containing {len(y_b)} wave patterns.")
            
        if st.session_state.batch_data is not None:
            X_b = st.session_state.batch_data
            y_b = st.session_state.batch_labels
            
            predictions_b = model.predict(X_b)
            pred_classes_b = np.argmax(predictions_b, axis=1)
            
            matches = (pred_classes_b == y_b)
            accuracy = (np.sum(matches) / len(matches)) * 100
            
            with col_b2:
                st.markdown("<h4 style='color: #0f172a;'>Batch Performance Metric</h4>", unsafe_allow_html=True)
                st.info(f"📋 **Evaluated Accuracy on Batch:** {accuracy:.2f}% ({np.sum(matches)} / {len(matches)} correct classifications)")

    # ------------------ TAB 3: METRICS & ARCHITECTURE ------------------
    with tab_metrics:
        col_m_left, col_m_right = st.columns([1, 1], gap="large")
        
        with col_m_left:
            st.markdown("<h3 style='color: #0f172a;'>Network Architecture</h3>", unsafe_allow_html=True)
            st.write("This diagram displays how variables pass through each layer of the model:")
            
            st.markdown("""
                <div class="card-container">
                    <div class="status-badge">Input Dimensions: (Length = 50, Channels = 1)</div>
                    <p style="margin-bottom: 5px; color:#0f172a;">🧬 <b>Layer 1: LSTM (Recurrent)</b></p>
                    <span style="color: #475569; font-size: 0.88rem;">Tracks sequential and periodic dynamics over 50 timesteps. (32 recurrent units)</span>
                    <hr style="border-color: #e2e8f0; margin: 12px 0;">
                    <p style="margin-bottom: 5px; color:#0f172a;">🛡️ <b>Layer 2: Dropout Regularizer</b></p>
                    <span style="color: #475569; font-size: 0.88rem;">Drops 20% of network nodes during training to prevent parameter memorization.</span>
                    <hr style="border-color: #e2e8f0; margin: 12px 0;">
                    <p style="margin-bottom: 5px; color:#0f172a;">🧠 <b>Layer 3: Dense layer</b></p>
                    <span style="color: #475569; font-size: 0.88rem;">Deep features connected via Rectified Linear Unit (ReLU) activation. (16 nodes)</span>
                    <hr style="border-color: #e2e8f0; margin: 12px 0;">
                    <p style="margin-bottom: 5px; color:#0f172a;">🎯 <b>Layer 4: Softmax Classification Head</b></p>
                    <span style="color: #475569; font-size: 0.88rem;">Converts processed outputs into normalized classification probabilities across three rhythm classes.</span>
                </div>
            """, unsafe_allow_html=True)
            
        with col_m_right:
            st.markdown("<h3 style='color: #0f172a;'>Local Validation Results</h3>", unsafe_allow_html=True)
            st.write("Confusion matrix output computed from testing sets on the local machine:")
            
            matrix_path = "confusion_matrix.png"
            if os.path.exists(matrix_path):
                st.image(matrix_path, caption="Confusion Matrix from local validation metrics", use_container_width=True)
            else:
                st.info("💡 **Local Plot Not Found.** Execute the 'evaluation.py' script locally to save the 'confusion_matrix.png' file and show it on this dashboard.")