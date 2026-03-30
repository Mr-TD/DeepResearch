import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM

# Load environment variables from .env file
load_dotenv()

# ============================================================================
# LLM Configuration - Gemini API Only
# ============================================================================
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY environment variable is not set. Please set it in .env file or as an environment variable.")

llm = LLM(
    model="gemini/gemini-2.5-flash",
    api_key=gemini_api_key
)
print("[INFO] Using Gemini API (gemini-2.5-flash) for LLM")

# Define the "Deep Thinking" Research Analyst Agent
researcher = Agent(
    role='Senior Deep Thinking Systems Analyst',
    goal='Uncover complex underlying patterns, break down problems step-by-step, and provide highly structured, comprehensive reasoning for any topic.',
    backstory=(
        "You are an elite analyst known for your logical deduction and systematic problem-solving skills. "
        "You do not give superficial answers. You enjoy taking complex topics apart, analyzing each component, "
        "and synthesizing them into a clear, reasoned framework."
    ),
    verbose=True,
    allow_delegation=False,
    llm=llm
)

# Define the final Synthesizer Agent
writer = Agent(
    role='Executive Summarizer',
    goal='Take deep analytical research and distill it into a structured, executive-level report.',
    backstory=(
        "You bridge the gap between deep, complex analysis and clear, actionable insights. "
        "You excel at structuring complex findings into well-organized documents."
    ),
    verbose=True,
    allow_delegation=False,
    llm=llm
)

# Define Tasks
research_task = Task(
    description=(
        "Conduct a deep, step-by-step analysis of the following formulation: "
        "'How might the widespread adoption of AI coding agents fundamentally alter the trajectory of human software engineering in the next 10 years?'\n"
        "1. Break the topic into logical components (economic, technical, sociological).\n"
        "2. Analyze the first-order and second-order effects of each component.\n"
        "3. Synthesize the findings into a core thesis."
    ),
    expected_output='A detailed, step-by-step analytical breakdown covering economic, technical, and sociological impacts.',
    agent=researcher,
)

synthesis_task = Task(
    description=(
        "Review the deep analysis provided by the Systems Analyst. "
        "Write a structured, formalized executive report. The report must include:\n"
        "- An Executive Summary\n"
        "- Key Findings (structured as bullet points)\n"
        "- Future Outlook\n"
        "- Strategic Recommendations for Software Engineers"
    ),
    expected_output='A highly polished executive report summarizing the detailed analysis.',
    agent=writer
)

# Instantiate your crew
tech_crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, synthesis_task],
    process=Process.sequential,  # Execute tasks sequentially
    verbose=True
)

if __name__ == "__main__":
    print("Starting the Deep Thinking Agent Crew...")
    print("-" * 50)
    print("Mode: Using Gemini API")
    print(f"API Key verified: {bool(gemini_api_key)}")
    print("-" * 50)
    
    try:
        # Kick off the execution
        result = tech_crew.kickoff()
        
        print("\n\n" + "="*50)
        print("FINAL EXECUTIVE REPORT")
        print("="*50)
        print(result)
    except Exception as e:
        print(f"\n[ERROR] An error occurred: {e}")
        print("\nTroubleshooting tips:")
        print("- Is GEMINI_API_KEY set correctly in .env file?")
        print("- Check your API quota at https://makersuite.google.com/")
        print("- Ensure python-dotenv is installed for .env file support")
