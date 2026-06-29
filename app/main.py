from fastapi import FastAPI
from pydantic import BaseModel
from app.services.llm_service import analyze_resume
from app.services.rag_service import get_relevant_data
from app.services.pinecone_service import search_pinecone

app = FastAPI()

class ResumeRequest(BaseModel):
    resume:str
    interests: str
    marks:str

@app.post("/analyze")
def analyze(data: ResumeRequest):
    resume = data.resume
    interests = data.interests
    marks = data.marks

    user_text = f"""
    Resume: {resume}
    Interests: {interests}
    Marks: {marks}
    """

    results = search_pinecone(user_text)

    context = [match["metadata"] for match in results["matches"]]
    context_str = str(context)

    result = analyze_resume(
        f"""
            =============================
            CAREER KNOWLEDGE BASE
            =============================

            The following information was retrieved from the vector database.

            Treat it as the authoritative source for your recommendations.

            {context}

            =============================
            STUDENT PROFILE
            =============================

            Resume

            {resume}

            Interests

            {interests}

            Academic Performance

            {marks}

            =============================
            TASK
            =============================

            Compare the student's profile with the Career Knowledge Base.

            Identify:

            - Suitable careers
            - Matching skills
            - Missing skills
            - Learning roadmap
            - Portfolio projects
            - Interview preparation
            - Resume improvements

            Do not recommend anything that is not supported by the provided Career Knowledge Base.

            If information is missing, clearly state:

            "Not enough information available in the provided context."
        """
    )

    return {"result": result}