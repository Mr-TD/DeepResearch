import os
import streamlit as st
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM

# Load environment variables
load_dotenv()

# ============================================================================
# Page Configuration
# ============================================================================
st.set_page_config(
    page_title="Deep Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# LLM Configuration
# ============================================================================
@st.cache_resource
def get_llm():
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    if not gemini_api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")
    
    return LLM(
        model="gemini/gemini-2.5-flash",
        api_key=gemini_api_key
    )

# ============================================================================
# Streamlit UI
# ============================================================================
st.title("🔬 Deep Research Agent System")
st.markdown("Powered by CrewAI + Gemini 2.5 Flash")
st.write("---")

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    research_topic = st.text_area(
        "Enter your research question:",
        value="How might the widespread adoption of AI coding agents fundamentally alter the trajectory of human software engineering in the next 10 years?",
        height=150,
        help="Enter a complex topic that you want the agents to analyze deeply"
    )
    
    analysis_depth = st.select_slider(
        "Analysis Depth:",
        options=["Basic", "Standard", "Deep"],
        value="Standard",
        help="Choose how deep the analysis should be"
    )
    
    st.divider()
    st.info("✅ Using Gemini 2.5 Flash API", icon="✅")

# Main Content Area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📊 Research Analysis")
    
    if st.button("🚀 Start Research Analysis", type="primary", use_container_width=True):
        try:
            # Show progress
            with st.spinner("Initializing agents..."):
                llm = get_llm()
            
            # Define Agents
            with st.spinner("Setting up research team..."):
                researcher = Agent(
                    role='Senior Deep Thinking Systems Analyst',
                    goal='Uncover complex underlying patterns, break down problems step-by-step, and provide highly structured, comprehensive reasoning for any topic.',
                    backstory=(
                        "You are an elite analyst known for your logical deduction and systematic problem-solving skills. "
                        "You do not give superficial answers. You enjoy taking complex topics apart, analyzing each component, "
                        "and synthesizing them into a clear, reasoned framework."
                    ),
                    verbose=False,
                    allow_delegation=False,
                    llm=llm
                )

                writer = Agent(
                    role='Executive Summarizer',
                    goal='Take deep analytical research and distill it into a structured, executive-level report.',
                    backstory=(
                        "You bridge the gap between deep, complex analysis and clear, actionable insights. "
                        "You excel at structuring complex findings into well-organized documents."
                    ),
                    verbose=False,
                    allow_delegation=False,
                    llm=llm
                )

            # Define Tasks based on depth
            depth_instructions = {
                "Basic": "Provide a concise analysis in 2-3 key points.",
                "Standard": "Provide a detailed analysis with multiple perspectives.",
                "Deep": "Provide an exhaustive analysis with deep component analysis and synthesis."
            }

            with st.spinner("Creating research tasks..."):
                research_task = Task(
                    description=(
                        f"Conduct a {analysis_depth.lower()} analysis of the following:\n"
                        f"'{research_topic}'\n\n"
                        f"Instructions: {depth_instructions[analysis_depth]}\n"
                        "Break the topic into logical components and analyze each thoroughly."
                    ),
                    expected_output='A detailed analytical breakdown with structured insights.',
                    agent=researcher,
                )

                synthesis_task = Task(
                    description=(
                        "Review the analysis provided. "
                        "Write a structured executive report including:\n"
                        "- Executive Summary\n"
                        "- Key Findings (as bullet points)\n"
                        "- Future Outlook\n"
                        "- Strategic Recommendations"
                    ),
                    expected_output='A polished executive report summarizing the analysis.',
                    agent=writer
                )

            # Create Crew
            with st.spinner("Assembling the research crew..."):
                tech_crew = Crew(
                    agents=[researcher, writer],
                    tasks=[research_task, synthesis_task],
                    process=Process.sequential,
                    verbose=False
                )

            # Execute
            progress_placeholder = st.empty()
            progress_placeholder.info("📍 Running deep analysis... This may take a minute.", icon="⏳")
            
            result = tech_crew.kickoff()
            
            progress_placeholder.success("✅ Analysis Complete!", icon="✅")
            
            # Display Results
            st.markdown("### 📋 Research Report")
            st.markdown(result)
            
            # Download options
            col1_down, col2_down = st.columns(2)
            with col1_down:
                st.download_button(
                    label="📥 Download Report (TXT)",
                    data=result,
                    file_name="research_report.txt",
                    mime="text/plain"
                )
            
            with col2_down:
                st.download_button(
                    label="📥 Download Report (MD)",
                    data=result,
                    file_name="research_report.md",
                    mime="text/markdown"
                )

        except Exception as e:
            st.error(f"❌ Error occurred: {str(e)}", icon="❌")
            st.warning("Troubleshooting tips:", icon="⚠️")
            st.info("- Verify GEMINI_API_KEY is set in .env file")
            st.info("- Check your API quota at https://makersuite.google.com/")
            st.info("- Ensure internet connection is active")

with col2:
    st.subheader("ℹ️ About")
    st.markdown("""
    ### System Overview
    - **Model**: Gemini 2.5 Flash
    - **Framework**: CrewAI
    - **Agents**: 2
      - Researcher
      - Synthesizer
    
    ### Features
    - Deep topic analysis
    - Multi-perspective review
    - Executive reporting
    - Download results
    """)

# Footer
st.divider()
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Built with Streamlit • CrewAI • Gemini 2.5 Flash"
    "</div>",
    unsafe_allow_html=True
)
