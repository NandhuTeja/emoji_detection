import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import re

# Set up the app
st.set_page_config(page_title="Enhanced Emotion Detector", page_icon="🤖")
st.title("Enhanced Emotion Detection with Emoji 🤖")

# Load model (with caching)
@st.cache_resource
def load_model():
    model_name = "SamLowe/roberta-base-go_emotions"  # More accurate model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return tokenizer, model

tokenizer, model = load_model()

# Enhanced emotion to emoji mapping (28 emotions)
EMOTION_EMOJI_MAP = {
    "admiration": "🤩", "amusement": "😄", "anger": "😠", "annoyance": "😤",
    "approval": "👍", "caring": "🤗", "confusion": "😕", "curiosity": "🤔",
    "desire": "😍", "disappointment": "😞", "disapproval": "👎", "disgust": "🤢",
    "embarrassment": "😳", "excitement": "😆", "fear": "😨", "gratitude": "🙏",
    "grief": "😥", "joy": "😊", "love": "❤️", "nervousness": "😬",
    "optimism": "😃", "pride": "🦁", "realization": "😲", "relief": "😌",
    "remorse": "😔", "sadness": "😢", "surprise": "😮", "neutral": "😐"
}

def preprocess_text(text):
    """Clean and preprocess input text"""
    # Remove excessive emojis (keep first one as context)
    emoji_pattern = re.compile("["
        u"\U0001F600-\U0001F64F"  # emoticons
        u"\U0001F300-\U0001F5FF"  # symbols & pictographs
        u"\U0001F680-\U0001F6FF"  # transport & map symbols
        u"\U0001F1E0-\U0001F1FF"  # flags (iOS)
        "]+", flags=re.UNICODE)
    
    # Keep first emoji as context, remove others to avoid confusion
    emojis = emoji_pattern.findall(text)
    clean_text = emoji_pattern.sub('', text).strip()
    
    if emojis:
        clean_text = f"{emojis[0]} {clean_text}"  # Prepend first emoji
    
    return clean_text or text  # Return original if empty after cleaning

def detect_emotion(text):
    try:
        processed_text = preprocess_text(text)
        inputs = tokenizer(processed_text, return_tensors="pt", truncation=True, padding=True)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Get top emotion with confidence score
        probabilities = torch.softmax(outputs.logits, dim=1)[0]
        top_prob, top_idx = torch.max(probabilities, dim=0)
        emotion = model.config.id2label[top_idx.item()].lower()
        
        # Only return if confidence > 60%, otherwise neutral
        if top_prob > 0.6:
            return emotion, EMOTION_EMOJI_MAP.get(emotion, "❓"), float(top_prob)
        return "neutral", EMOTION_EMOJI_MAP["neutral"], float(top_prob)
    
    except Exception as e:
        st.error(f"Error in analysis: {str(e)}")
        return "error", "❌", 0.0

# Main app interface
user_input = st.text_area("How are you feeling today?", 
                         placeholder="Type your text or emoji here...",
                         height=150)

if st.button("Detect Emotion"):
    if user_input.strip():
        with st.spinner("Analyzing with enhanced model..."):
            emotion, emoji, confidence = detect_emotion(user_input)
            
            st.success("Analysis complete!")
            st.subheader("Result:")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Detected Emotion", emotion)
            with col2:
                st.metric("Emoji", emoji)
            with col3:
                st.metric("Confidence", f"{confidence*100:.1f}%")
                
            if confidence < 0.7:
                st.warning("Low confidence in this prediction. Try being more specific.")
            else:
                st.balloons()
    else:
        st.warning("Please enter some text to analyze")

# Add some info
st.markdown("---")
st.markdown("""
### **How this improved version works:**
1. Uses a **more advanced model** (RoBERTa) trained on 28 emotions
2. **Preprocesses text** to handle emojis intelligently
3. Shows **confidence scores** for each prediction
4. Only returns strong predictions (>60% confidence)
5. Falls back to neutral when unsure

**Try these examples:**
- "I'm so excited for the concert! 🎉" → 😄 (excitement)
- "This is disgusting 🤮" → 🤢 (disgust)
- "Meh, whatever" → 😐 (neutral)
""")