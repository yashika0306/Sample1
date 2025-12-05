import streamlit as st
import cv2
import numpy as np
import time
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import pandas as pd

from modules.micro_expression_detector import MicroExpressionDetector
from models.expression_classifier import ExpressionClassifier
from modules.animal_translator import AnimalTranslator, CueType
from utils.preprocess import extract_facial_features
from utils.video_utils import create_placeholder_frame, draw_face_mesh
from services.emotion_logger import EmotionLogger


st.set_page_config(
    page_title="Human Micro-Expression Translator for Animals",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .emotion-box {
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 0.5rem 0;
    }
    .cue-indicator {
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        text-align: center;
    }
    .led-indicator {
        width: 50px;
        height: 50px;
        border-radius: 50%;
        display: inline-block;
        margin: 10px;
        box-shadow: 0 0 20px currentColor;
    }
    .log-entry {
        padding: 0.5rem;
        margin: 0.25rem 0;
        border-radius: 5px;
        background-color: #f0f2f6;
        font-size: 0.9rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stButton button {
        width: 100%;
    }
    .analytics-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_detector():
    """Initialize and cache the micro-expression detector."""
    return MicroExpressionDetector(
        detection_threshold=0.015,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )


@st.cache_resource
def get_classifier():
    """Initialize and cache the emotion classifier."""
    return ExpressionClassifier(
        confidence_threshold=0.3,
        smoothing_factor=0.7
    )


@st.cache_resource
def get_translator():
    """Initialize and cache the animal translator."""
    return AnimalTranslator(default_species='Dog')


@st.cache_resource
def get_logger():
    """Initialize and cache the emotion logger."""
    return EmotionLogger()


def init_session_state():
    """Initialize session state variables."""
    if 'detection_active' not in st.session_state:
        st.session_state.detection_active = False
    if 'selected_species' not in st.session_state:
        st.session_state.selected_species = 'Dog'
    if 'translator_active' not in st.session_state:
        st.session_state.translator_active = True
    if 'activity_log' not in st.session_state:
        st.session_state.activity_log = []
    if 'emotion_history' not in st.session_state:
        st.session_state.emotion_history = []
    if 'current_emotion' not in st.session_state:
        st.session_state.current_emotion = 'Neutral'
    if 'current_confidence' not in st.session_state:
        st.session_state.current_confidence = 0.0
    if 'current_probabilities' not in st.session_state:
        st.session_state.current_probabilities = {}
    if 'current_cue' not in st.session_state:
        st.session_state.current_cue = None
    if 'demo_mode' not in st.session_state:
        st.session_state.demo_mode = True
    if 'current_page' not in st.session_state:
        st.session_state.current_page = 'Detection'


def add_log_entry(message: str, log_type: str = 'info'):
    """Add entry to activity log."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    entry = {
        'timestamp': timestamp,
        'message': message,
        'type': log_type
    }
    st.session_state.activity_log.insert(0, entry)
    if len(st.session_state.activity_log) > 50:
        st.session_state.activity_log = st.session_state.activity_log[:50]


def create_probability_chart(probabilities: dict) -> go.Figure:
    """Create an interactive probability bar chart."""
    emotions = list(probabilities.keys())
    values = [probabilities[e] * 100 for e in emotions]
    
    colors = {
        'Happiness': '#00FF00',
        'Fear': '#0000FF',
        'Anger': '#FF0000',
        'Surprise': '#FFFF00',
        'Disgust': '#800080',
        'Neutral': '#808080'
    }
    
    bar_colors = [colors.get(e, '#808080') for e in emotions]
    
    fig = go.Figure(data=[
        go.Bar(
            x=emotions,
            y=values,
            marker_color=bar_colors,
            text=[f'{v:.1f}%' for v in values],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title='Emotion Probabilities',
        xaxis_title='Emotion',
        yaxis_title='Probability (%)',
        yaxis_range=[0, 100],
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    
    return fig


def render_led_indicator(color: str, blinking: bool = False):
    """Render an LED indicator."""
    color_hex = {
        'red': '#FF0000',
        'green': '#00FF00',
        'blue': '#0000FF',
        'yellow': '#FFFF00',
        'white': '#FFFFFF'
    }.get(color, '#FFFFFF')
    
    blink_style = "animation: blink 0.5s infinite;" if blinking else ""
    
    st.markdown(f"""
    <style>
        @keyframes blink {{
            0% {{ opacity: 1; }}
            50% {{ opacity: 0.3; }}
            100% {{ opacity: 1; }}
        }}
    </style>
    <div style="
        width: 60px;
        height: 60px;
        border-radius: 50%;
        background-color: {color_hex};
        box-shadow: 0 0 30px {color_hex}, 0 0 60px {color_hex};
        margin: 20px auto;
        {blink_style}
    "></div>
    """, unsafe_allow_html=True)


def render_cue_display(cue_output: dict):
    """Render the current cue visualization."""
    if not cue_output or not cue_output.get('active', False):
        st.info("No active cue")
        return
    
    cue_type = cue_output.get('type', 'none')
    
    if cue_type == 'led':
        led_info = cue_output.get('led', {})
        st.markdown("### LED Output")
        render_led_indicator(
            led_info.get('color', 'white'),
            led_info.get('blinking', False)
        )
        st.caption(cue_output.get('description', ''))
        
    elif cue_type == 'tone':
        tone_info = cue_output.get('tone', {})
        st.markdown("### Tone Output")
        st.markdown(f"""
        <div style="
            text-align: center;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 10px;
            color: white;
        ">
            <h2>🔊 {tone_info.get('frequency', 440)} Hz</h2>
            <p>Pattern: {tone_info.get('pattern', 'continuous')}</p>
        </div>
        """, unsafe_allow_html=True)
        st.caption(cue_output.get('description', ''))
        
    elif cue_type == 'vibration':
        vib_info = cue_output.get('vibration', {})
        intensity = vib_info.get('intensity', 0.5)
        st.markdown("### Vibration Output")
        st.markdown(f"""
        <div style="
            text-align: center;
            padding: 20px;
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            border-radius: 10px;
            color: white;
        ">
            <h2>📳 Intensity: {intensity*100:.0f}%</h2>
            <p>Pattern: {vib_info.get('pattern', 'continuous')}</p>
        </div>
        """, unsafe_allow_html=True)
        st.caption(cue_output.get('description', ''))


def generate_demo_data():
    """Generate demo data for testing without camera."""
    import random
    
    emotions = ['Happiness', 'Fear', 'Anger', 'Surprise', 'Disgust', 'Neutral']
    
    base_probs = {e: random.uniform(0.05, 0.2) for e in emotions}
    
    dominant = random.choice(emotions)
    base_probs[dominant] = random.uniform(0.4, 0.8)
    
    total = sum(base_probs.values())
    probabilities = {e: v/total for e, v in base_probs.items()}
    
    predicted_emotion = max(probabilities, key=probabilities.get)
    confidence = probabilities[predicted_emotion]
    
    return predicted_emotion, confidence, probabilities


def render_detection_page():
    """Render the main detection page."""
    detector = get_detector()
    classifier = get_classifier()
    translator = get_translator()
    logger = get_logger()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Video Feed & Detection")
        
        video_placeholder = st.empty()
        
        if st.session_state.demo_mode:
            placeholder_frame = create_placeholder_frame(
                640, 480, 
                "Demo Mode Active - Click 'Run Detection' for simulated data"
            )
            video_placeholder.image(placeholder_frame, channels="BGR", use_container_width=True)
            
            if st.button("Run Detection (Demo)", key="run_demo"):
                emotion, confidence, probabilities = generate_demo_data()
                
                st.session_state.current_emotion = emotion
                st.session_state.current_confidence = confidence
                st.session_state.current_probabilities = probabilities
                
                st.session_state.emotion_history.append({
                    'timestamp': time.time(),
                    'emotion': emotion,
                    'confidence': confidence
                })
                
                if len(st.session_state.emotion_history) > 100:
                    st.session_state.emotion_history = st.session_state.emotion_history[-100:]
                
                cue_type = 'none'
                cue_description = ''
                
                if st.session_state.translator_active:
                    cue = translator.translate_emotion(emotion, st.session_state.selected_species)
                    st.session_state.current_cue = translator.output_cue(cue)
                    cue_type = cue.type.value
                    cue_description = cue.description
                    add_log_entry(
                        f"Detected: {emotion} ({confidence*100:.1f}%) → {cue.type.value.upper()}", 
                        'detection'
                    )
                else:
                    add_log_entry(f"Detected: {emotion} ({confidence*100:.1f}%)", 'detection')
                
                if logger.is_available:
                    logger.log_emotion(
                        emotion=emotion,
                        confidence=confidence,
                        probabilities=probabilities,
                        species=st.session_state.selected_species,
                        cue_type=cue_type,
                        cue_description=cue_description
                    )
                
                st.rerun()
        else:
            st.info("Camera mode: In browser environments, camera access may be limited. Use Demo Mode for testing.")
            
            uploaded_file = st.file_uploader("Upload an image for analysis", type=['jpg', 'jpeg', 'png'])
            
            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                
                result = detector.process_frame(frame)
                
                if result.landmarks is not None:
                    display_frame = draw_face_mesh(frame, result.landmarks)
                    
                    h, w = frame.shape[:2]
                    features = extract_facial_features(result.landmarks, (h, w))
                    
                    prediction = classifier.classify(
                        features,
                        result.facial_regions,
                        result.intensity
                    )
                    
                    st.session_state.current_emotion = prediction.emotion
                    st.session_state.current_confidence = prediction.confidence
                    st.session_state.current_probabilities = prediction.probabilities
                    
                    cue_type = 'none'
                    cue_description = ''
                    
                    if st.session_state.translator_active:
                        cue = translator.translate_emotion(
                            prediction.emotion, 
                            st.session_state.selected_species
                        )
                        st.session_state.current_cue = translator.output_cue(cue)
                        cue_type = cue.type.value
                        cue_description = cue.description
                        add_log_entry(
                            f"Detected: {prediction.emotion} ({prediction.confidence*100:.1f}%) → {cue.type.value.upper()}",
                            'detection'
                        )
                    
                    if logger.is_available:
                        logger.log_emotion(
                            emotion=prediction.emotion,
                            confidence=prediction.confidence,
                            probabilities=prediction.probabilities,
                            species=st.session_state.selected_species,
                            cue_type=cue_type,
                            cue_description=cue_description
                        )
                    
                    video_placeholder.image(display_frame, channels="BGR", use_container_width=True)
                else:
                    video_placeholder.image(frame, channels="BGR", use_container_width=True)
                    st.warning("No face detected in the image")
        
        if st.session_state.current_probabilities:
            st.plotly_chart(
                create_probability_chart(st.session_state.current_probabilities),
                use_container_width=True
            )
    
    with col2:
        st.subheader("Current Detection")
        
        emotion_colors = {
            'Happiness': '#00FF00',
            'Fear': '#0000FF',
            'Anger': '#FF0000',
            'Surprise': '#FFFF00',
            'Disgust': '#800080',
            'Neutral': '#808080'
        }
        
        emotion_emojis = {
            'Happiness': '😊',
            'Fear': '😨',
            'Anger': '😠',
            'Surprise': '😮',
            'Disgust': '🤢',
            'Neutral': '😐'
        }
        
        current_color = emotion_colors.get(st.session_state.current_emotion, '#808080')
        current_emoji = emotion_emojis.get(st.session_state.current_emotion, '❓')
        
        st.markdown(f"""
        <div style="
            padding: 20px;
            border-radius: 15px;
            background: linear-gradient(135deg, {current_color}33 0%, {current_color}11 100%);
            border: 2px solid {current_color};
            text-align: center;
            margin-bottom: 20px;
        ">
            <h1 style="font-size: 3rem; margin: 0;">{current_emoji}</h1>
            <h2 style="color: {current_color}; margin: 10px 0;">{st.session_state.current_emotion}</h2>
            <p style="font-size: 1.2rem;">Confidence: {st.session_state.current_confidence*100:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.subheader(f"Animal Cue ({st.session_state.selected_species})")
        
        if st.session_state.current_cue:
            render_cue_display(st.session_state.current_cue)
        else:
            st.info("No cue generated yet")
        
        st.markdown("---")
        
        st.subheader("Activity Log")
        
        log_container = st.container()
        with log_container:
            if st.session_state.activity_log:
                for entry in st.session_state.activity_log[:10]:
                    icon = '🔵' if entry['type'] == 'info' else '🟢'
                    st.markdown(f"""
                    <div class="log-entry">
                        {icon} [{entry['timestamp']}] {entry['message']}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.caption("No activity yet")


def render_analytics_page():
    """Render the analytics dashboard page."""
    logger = get_logger()
    
    st.subheader("Emotion Analytics Dashboard")
    
    if not logger.is_available:
        st.warning("Database connection not available. Analytics require database access.")
        st.info("The application will continue to work, but data will not be persisted.")
        return
    
    col1, col2, col3, col4 = st.columns(4)
    
    emotion_dist = logger.get_emotion_distribution(hours=24)
    total_detections = sum(emotion_dist.values()) if emotion_dist else 0
    
    confidence_stats = logger.get_confidence_stats()
    avg_confidence = confidence_stats.get('average', 0) * 100
    
    species_usage = logger.get_species_usage()
    most_used_species = max(species_usage, key=species_usage.get) if species_usage else "N/A"
    
    session_summary = logger.get_session_summary()
    dominant_emotion = session_summary.get('dominant_emotion', 'N/A')
    
    with col1:
        st.metric("Total Detections (24h)", total_detections)
    
    with col2:
        st.metric("Avg Confidence", f"{avg_confidence:.1f}%")
    
    with col3:
        st.metric("Most Used Species", most_used_species)
    
    with col4:
        st.metric("Dominant Emotion", dominant_emotion)
    
    st.markdown("---")
    
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.subheader("Emotion Distribution (24h)")
        if emotion_dist:
            emotion_colors = {
                'Happiness': '#00FF00',
                'Fear': '#0000FF',
                'Anger': '#FF0000',
                'Surprise': '#FFFF00',
                'Disgust': '#800080',
                'Neutral': '#808080'
            }
            
            fig = go.Figure(data=[go.Pie(
                labels=list(emotion_dist.keys()),
                values=list(emotion_dist.values()),
                hole=0.4,
                marker_colors=[emotion_colors.get(e, '#808080') for e in emotion_dist.keys()]
            )])
            fig.update_layout(
                height=350,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No emotion data available yet. Run some detections first!")
    
    with chart_col2:
        st.subheader("Species Usage")
        if species_usage:
            fig = go.Figure(data=[go.Bar(
                x=list(species_usage.keys()),
                y=list(species_usage.values()),
                marker_color='#667eea'
            )])
            fig.update_layout(
                height=350,
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis_title="Species",
                yaxis_title="Detection Count"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No species usage data available yet.")
    
    st.markdown("---")
    
    st.subheader("Hourly Activity")
    hourly_data = logger.get_hourly_activity(hours=24)
    if hourly_data:
        hours = [d['hour'] for d in hourly_data]
        counts = [d['count'] for d in hourly_data]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hours,
            y=counts,
            mode='lines+markers',
            name='Detections',
            line=dict(color='#667eea', width=2),
            marker=dict(size=8)
        ))
        fig.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis_title="Time",
            yaxis_title="Detections",
            xaxis=dict(tickangle=45)
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No hourly activity data available yet.")
    
    st.markdown("---")
    
    st.subheader("Recent Detection Logs")
    recent_logs = logger.get_recent_logs(limit=20)
    if recent_logs:
        df = pd.DataFrame(recent_logs)
        df = df[['timestamp', 'emotion', 'confidence', 'species', 'cue_type']]
        df['confidence'] = df['confidence'].apply(lambda x: f"{x*100:.1f}%" if x else "N/A")
        df.columns = ['Timestamp', 'Emotion', 'Confidence', 'Species', 'Cue Type']
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No detection logs available yet.")
    
    st.markdown("---")
    
    st.subheader("Session History")
    sessions = logger.get_all_sessions(limit=10)
    if sessions:
        session_data = []
        for s in sessions:
            session_data.append({
                'Session ID': s.get('session_id', 'N/A'),
                'Start Time': s.get('start_time', 'N/A'),
                'Detections': s.get('total_detections', 0),
                'Dominant Emotion': s.get('dominant_emotion', 'N/A'),
                'Species': s.get('species_used', 'N/A')
            })
        st.dataframe(pd.DataFrame(session_data), use_container_width=True, hide_index=True)
    else:
        st.info("No session history available yet.")


def render_info_section():
    """Render the How It Works section."""
    st.markdown("---")
    st.subheader("How It Works")
    
    info_col1, info_col2, info_col3, info_col4 = st.columns(4)
    
    with info_col1:
        st.markdown("""
        <div style="text-align: center; padding: 20px; background: #f0f2f6; border-radius: 10px;">
            <h2>📸</h2>
            <h4>Capture</h4>
            <p>High-FPS video capture with facial landmark detection</p>
        </div>
        """, unsafe_allow_html=True)
    
    with info_col2:
        st.markdown("""
        <div style="text-align: center; padding: 20px; background: #f0f2f6; border-radius: 10px;">
            <h2>🔍</h2>
            <h4>Detect</h4>
            <p>Micro-expression detection using motion analysis</p>
        </div>
        """, unsafe_allow_html=True)
    
    with info_col3:
        st.markdown("""
        <div style="text-align: center; padding: 20px; background: #f0f2f6; border-radius: 10px;">
            <h2>🧠</h2>
            <h4>Classify</h4>
            <p>AI-powered emotion classification with probabilities</p>
        </div>
        """, unsafe_allow_html=True)
    
    with info_col4:
        st.markdown("""
        <div style="text-align: center; padding: 20px; background: #f0f2f6; border-radius: 10px;">
            <h2>🐾</h2>
            <h4>Translate</h4>
            <p>Species-specific cue generation (LED, tone, vibration)</p>
        </div>
        """, unsafe_allow_html=True)


def main():
    """Main application function."""
    init_session_state()
    
    detector = get_detector()
    classifier = get_classifier()
    translator = get_translator()
    
    st.markdown('<h1 class="main-header">Human Micro-Expression Translator for Animals</h1>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select Page:",
            options=['Detection', 'Analytics'],
            index=0 if st.session_state.current_page == 'Detection' else 1
        )
        st.session_state.current_page = page
        
        st.markdown("---")
        st.header("Settings")
        
        st.subheader("Animal Species")
        species = st.selectbox(
            "Select target animal:",
            options=AnimalTranslator.get_supported_species(),
            index=AnimalTranslator.get_supported_species().index(st.session_state.selected_species) 
                  if st.session_state.selected_species in AnimalTranslator.get_supported_species() else 0
        )
        if species != st.session_state.selected_species:
            st.session_state.selected_species = species
            translator.set_species(species)
            add_log_entry(f"Species changed to {species}", 'info')
        
        st.markdown("---")
        
        st.subheader("Controls")
        
        demo_mode = st.checkbox("Demo Mode (No Camera)", value=st.session_state.demo_mode)
        st.session_state.demo_mode = demo_mode
        
        translator_active = st.checkbox("Enable Translator", value=st.session_state.translator_active)
        st.session_state.translator_active = translator_active
        
        if st.button("Clear Logs"):
            st.session_state.activity_log = []
            st.rerun()
        
        if st.button("Reset Detection"):
            detector.reset()
            classifier.reset()
            st.session_state.emotion_history = []
            add_log_entry("Detection reset", 'info')
            st.rerun()
        
        st.markdown("---")
        
        st.subheader("Species Cue Mappings")
        species_info = translator.get_species_info(species)
        
        for emotion, info in species_info['emotions'].items():
            with st.expander(f"{emotion}"):
                st.write(f"**Cue Type:** {info['cue_type'].upper()}")
                st.write(f"**Description:** {info['description']}")
    
    st.markdown("---")
    
    if st.session_state.current_page == 'Detection':
        render_detection_page()
        render_info_section()
    else:
        render_analytics_page()
    
    st.markdown("---")
    st.caption("Human Micro-Expression Translator for Animals | AI-Based Real-Time Emotion Detection & Translation")


if __name__ == "__main__":
    main()
