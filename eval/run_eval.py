import asyncio
import json
from typing import List

import httpx
from rapidfuzz import fuzz, process


CATALOG_NAMES = [
    "Verify G+", "OPQ32", "Verify Interactive", "MQM", "Verify G+ Technical",
    "Situational Judgment Test", "Verify Numerical Reasoning", "Verify Verbal Reasoning",
    "Verify Inductive Reasoning", "OPQ32 Compact", "Culture Add", "Verify Coding",
    "Data Analysis", "Critical Thinking Test", "General Ability Test", "Sales Assessment",
    "Customer Service Assessment", "Leadership Assessment", "Graduate Assessment",
    "Technical Skills Assessment", "Workplace Personality", "Verify Spatial Reasoning",
    "Checkware Technical Test", "Occupational Personality Questionnaire", "MQM Executive",
    "Verify G+ Graduate", "Business Analyst Assessment", "Finance Assessment",
    "Project Management Assessment", "Call Center Assessment", "Administrative Assessment",
    "Team Leader Assessment", "Graduate Manager Assessment", "Verify Check",
    "Occupational Entry Level Assessment", "Workplace Fundamentals", "Verify Mechanical Reasoning",
    "Diagrammatic Reasoning", "Abstract Reasoning", "Numerical Test", "Verbal Test",
    "Inductive Reasoning Test", "Deductive Reasoning Test", "Cognitive Ability Test",
    "Situational Strengths Test", "Culture Fit", "Motivation Assessment", "Behavioral Assessment",
    "Competency Assessment", "Skills Assessment", "Knowledge Assessment", "Technical Assessment",
    "Programming Test", "Software Testing Assessment", "Network Assessment", "Security Assessment",
    "Database Assessment", "Cloud Computing Assessment", "DevOps Assessment", "Data Science Assessment",
    "Machine Learning Assessment", "AI Assessment", "Business Intelligence Assessment",
    "SQL Assessment", "Java Assessment", "Python Assessment", "C# Assessment", "JavaScript Assessment",
    "HTML CSS Assessment", "Excel Assessment", "PowerPoint Assessment", "Word Assessment",
    "Accounting Assessment", "Auditing Assessment", "Tax Assessment", "Risk Assessment",
    "Compliance Assessment", "Legal Assessment", "HR Assessment", "Recruitment Assessment",
    "Training Assessment", "Change Management Assessment", "Strategy Assessment",
    "Innovation Assessment", "Problem Solving Assessment", "Decision Making Assessment",
    "Analytical Skills Test", "Logical Reasoning Test", "Spatial Awareness Test",
    "Error Checking Test", "Attention to Detail Test", "Clerical Test", "Filing Test",
    "Keyboard Skills Test", "Data Entry Test", "Speed Test", "Accuracy Test", "Memory Test",
    "Personality Questionnaire", "Behavioral Personality Test", "DISC Assessment", "MBTI Assessment",
    "Emotional Intelligence Test", "Assertiveness Test", "Conflict Resolution Test",
    "Time Management Test", "Stress Management Test", "Teamwork Assessment",
    "Communication Skills Test", "Presentation Skills Test", "Negotiation Skills Test",
    "Customer Skills Test", "Sales Skills Test", "Marketing Skills Test"
]


def fuzzy_match(name: str, threshold: int = 70) -> str:
    """Find best fuzzy match for a name in catalog."""
    match = process.extractOne(name, CATALOG_NAMES, scorer=fuzz.token_set_ratio, score_cutoff=threshold)
    if match:
        return match[0]
    return name


def recall_at_k(recommended: List[str], relevant: List[str], k: int = 10) -> float:
    if not relevant:
        return 1.0
    recommended_names = {r.lower() for r in recommended[:k]}
    relevant_normalized = {fuzzy_match(r.lower()).lower() for r in relevant}
    hits = len(recommended_names & relevant_normalized)
    return hits / len(relevant)


async def simulate_conversation(trace: dict, agent_url: str) -> float:
    persona = trace.get("persona", "unknown")
    messages = trace.get("messages", [])
    expected_shortlist = trace.get("expected_shortlist", [])
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        conversation = []
        
        for msg in messages:
            if msg.get("role") == "user":
                conversation.append({"role": "user", "content": msg["content"]})
                
                try:
                    response = await client.post(
                        f"{agent_url}/chat",
                        json={"messages": conversation}
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        
                        if data.get("end_of_conversation"):
                            break
                        
                        if data.get("recommendations"):
                            rec_names = [r["name"] for r in data["recommendations"]]
                            print(f"    Recommendations: {rec_names[:3]}...")
                            score = recall_at_k(rec_names, expected_shortlist)
                            return score
                        else:
                            print(f"    Reply: {data.get('reply', '')[:100]}")
                        
                        conversation.append({"role": "assistant", "content": data.get("reply", "")})
                    else:
                        print(f"Error for {persona}: {response.status_code}")
                        break
                except Exception as e:
                    print(f"Exception for {persona}: {e}")
                    break
        
        return 0.0


async def run_all_traces(traces_path: str, agent_url: str):
    with open(traces_path, "r") as f:
        traces = json.load(f)
    
    scores = []
    for trace in traces:
        persona = trace.get("persona", "unknown")
        print(f"Running trace: {persona}")
        score = await simulate_conversation(trace, agent_url)
        scores.append(score)
        print(f"  Recall@10 = {score:.3f}")
        await asyncio.sleep(2)
    
    mean_score = sum(scores) / len(scores) if scores else 0.0
    print(f"\nMean Recall@10: {mean_score:.3f}")
    return mean_score


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python eval/run_eval.py <traces_path> <agent_url>")
        sys.exit(1)
    
    traces_path = sys.argv[1]
    agent_url = sys.argv[2]
    
    asyncio.run(run_all_traces(traces_path, agent_url))
