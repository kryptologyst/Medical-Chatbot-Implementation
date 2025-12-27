"""Streamlit demo application for medical chatbot."""

import streamlit as st
import json
import time
from typing import Dict, Any, List
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from pathlib import Path
import sys

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.models.chatbot import MedicalChatbot
from src.utils import load_config, set_seed
from src.data.generator import MedicalConversationGenerator
from src.metrics.evaluator import MedicalChatbotEvaluator


def initialize_session_state():
    """Initialize Streamlit session state."""
    if 'chatbot' not in st.session_state:
        st.session_state.chatbot = None
    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []
    if 'config' not in st.session_state:
        st.session_state.config = None


def load_chatbot_config():
    """Load chatbot configuration."""
    try:
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        config = load_config(config_path)
        return config
    except Exception as e:
        st.error(f"Error loading configuration: {e}")
        return None


def initialize_chatbot():
    """Initialize the medical chatbot."""
    if st.session_state.chatbot is None:
        with st.spinner("Loading medical chatbot..."):
            try:
                config = load_chatbot_config()
                if config:
                    st.session_state.config = config
                    st.session_state.chatbot = MedicalChatbot(config)
                    st.success("Medical chatbot loaded successfully!")
                else:
                    st.error("Failed to load configuration")
            except Exception as e:
                st.error(f"Error initializing chatbot: {e}")


def display_disclaimer():
    """Display medical disclaimer."""
    st.warning("""
    ⚠️ **IMPORTANT MEDICAL DISCLAIMER**
    
    This is a research demonstration chatbot only. It is NOT intended for clinical use or medical advice.
    Always consult qualified healthcare professionals for medical concerns.
    """)


def chat_interface():
    """Main chat interface."""
    st.subheader("Chat with Medical Assistant")
    
    # Chat input
    user_input = st.text_input(
        "Ask about your health concerns:",
        placeholder="e.g., I have a fever and cough",
        key="user_input"
    )
    
    # Chat buttons
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        if st.button("Send", type="primary"):
            if user_input.strip():
                process_user_input(user_input)
    
    with col2:
        if st.button("Clear History"):
            st.session_state.conversation_history = []
            st.rerun()
    
    with col3:
        if st.button("Generate Sample"):
            generate_sample_conversation()
    
    # Display conversation history
    display_conversation_history()


def process_user_input(user_input: str):
    """Process user input and generate response."""
    if st.session_state.chatbot is None:
        st.error("Chatbot not initialized. Please refresh the page.")
        return
    
    # Generate response
    with st.spinner("Generating response..."):
        start_time = time.time()
        
        try:
            result = st.session_state.chatbot.chat(user_input, return_metadata=True)
            response_time = time.time() - start_time
            
            # Add to conversation history
            conversation_entry = {
                'user_input': user_input,
                'response': result['response'],
                'method': result['method'],
                'safety_score': result['safety_score'],
                'symptoms_detected': result['symptoms_detected'],
                'phi_detected': result['phi_detected'],
                'response_time': response_time,
                'timestamp': time.time()
            }
            
            st.session_state.conversation_history.append(conversation_entry)
            
        except Exception as e:
            st.error(f"Error generating response: {e}")


def generate_sample_conversation():
    """Generate a sample conversation."""
    if st.session_state.chatbot is None:
        st.error("Chatbot not initialized. Please refresh the page.")
        return
    
    # Generate sample input
    generator = MedicalConversationGenerator(st.session_state.config or {})
    sample_conv = generator.generate_conversation()
    
    # Process the sample
    process_user_input(sample_conv['user_query'])


def display_conversation_history():
    """Display conversation history."""
    if not st.session_state.conversation_history:
        st.info("No conversations yet. Start by asking a health-related question!")
        return
    
    st.subheader("Conversation History")
    
    for i, conv in enumerate(reversed(st.session_state.conversation_history)):
        with st.expander(f"Conversation {len(st.session_state.conversation_history) - i}"):
            # User input
            st.write("**You:**")
            st.write(conv['user_input'])
            
            # Response
            st.write("**Medical Assistant:**")
            st.write(conv['response'])
            
            # Metadata
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Method", conv['method'])
            
            with col2:
                st.metric("Safety Score", f"{conv['safety_score']:.2f}")
            
            with col3:
                st.metric("Response Time", f"{conv['response_time']:.2f}s")
            
            with col4:
                st.metric("Symptoms", len(conv['symptoms_detected']))
            
            # Additional info
            if conv['symptoms_detected']:
                st.write(f"**Detected symptoms:** {', '.join(conv['symptoms_detected'])}")
            
            if conv['phi_detected']:
                st.warning("⚠️ Personal information detected in input")


def display_analytics():
    """Display conversation analytics."""
    if not st.session_state.conversation_history:
        st.info("No conversation data available yet.")
        return
    
    st.subheader("Conversation Analytics")
    
    # Convert to DataFrame
    df = pd.DataFrame(st.session_state.conversation_history)
    
    # Metrics overview
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Conversations", len(df))
    
    with col2:
        avg_safety = df['safety_score'].mean()
        st.metric("Avg Safety Score", f"{avg_safety:.2f}")
    
    with col3:
        avg_response_time = df['response_time'].mean()
        st.metric("Avg Response Time", f"{avg_response_time:.2f}s")
    
    with col4:
        rule_based_count = (df['method'] == 'rule_based').sum()
        st.metric("Rule-based Responses", rule_based_count)
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Safety score distribution
        fig_safety = px.histogram(
            df, x='safety_score', 
            title="Safety Score Distribution",
            nbins=10
        )
        st.plotly_chart(fig_safety, use_container_width=True)
    
    with col2:
        # Response time distribution
        fig_time = px.histogram(
            df, x='response_time',
            title="Response Time Distribution",
            nbins=10
        )
        st.plotly_chart(fig_time, use_container_width=True)
    
    # Method distribution
    method_counts = df['method'].value_counts()
    fig_method = px.pie(
        values=method_counts.values,
        names=method_counts.index,
        title="Response Method Distribution"
    )
    st.plotly_chart(fig_method, use_container_width=True)


def display_model_info():
    """Display model information."""
    if st.session_state.chatbot is None:
        st.info("Chatbot not initialized.")
        return
    
    st.subheader("Model Information")
    
    stats = st.session_state.chatbot.get_stats()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Device:**", stats['device'])
        st.write("**Model:**", stats['model_name'])
        st.write("**Privacy Enabled:**", stats['privacy_enabled'])
    
    with col2:
        st.write("**Rule Patterns:**", stats['rule_patterns_count'])
        st.write("**Safety Threshold:**", stats['safety_threshold'])


def main():
    """Main Streamlit application."""
    # Set page config
    st.set_page_config(
        page_title="Medical Chatbot Demo",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize session state
    initialize_session_state()
    
    # Header
    st.title("🏥 Medical Chatbot Demo")
    st.markdown("Research-grade medical chatbot for symptom checking and health queries")
    
    # Display disclaimer
    display_disclaimer()
    
    # Initialize chatbot
    initialize_chatbot()
    
    # Sidebar
    with st.sidebar:
        st.header("Navigation")
        page = st.selectbox(
            "Choose a page:",
            ["Chat", "Analytics", "Model Info"]
        )
    
    # Main content
    if page == "Chat":
        chat_interface()
    elif page == "Analytics":
        display_analytics()
    elif page == "Model Info":
        display_model_info()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **Disclaimer**: This is a research demonstration only. Not for clinical use.
    Always consult healthcare professionals for medical advice.
    """)


if __name__ == "__main__":
    main()
