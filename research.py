import os
from dotenv import load_dotenv
from typing import TypedDict, Optional
from datetime import datetime
from io import BytesIO

from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser

from langgraph.graph import StateGraph, START, END

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

# --------------------------------------------------
# 1. ENV SETUP
# --------------------------------------------------
load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "document.pdf")
LOGO_PATH = os.path.join(BASE_DIR, "LOGO.jpeg")  # Optional logo

# --------------------------------------------------
# 2. MODEL
# --------------------------------------------------
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)

# --------------------------------------------------
# 3. DOCUMENT INDEXING
# --------------------------------------------------
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = FAISS.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

# --------------------------------------------------
# 4. DETERMINISTIC SOIL RULES (CRITICAL)
# --------------------------------------------------
IDEAL_RANGES = {
    "ph": (6.0, 7.5),
    "oc": (0.75, 1.50)
}

def interpret_value(value: float, low: float, high: float) -> str:
    """Interpret if value is Low, Optimal, or High"""
    if value < low:
        return "Low"
    elif value > high:
        return "High"
    return "Optimal"

def get_color_for_interpretation(interpretation: str) -> colors.Color:
    """Get color based on interpretation"""
    if interpretation == "Optimal":
        return colors.Color(0.8, 1, 0.8)  # Light green
    elif interpretation == "Low":
        return colors.Color(1, 0.9, 0.8)  # Light orange
    else:  # High
        return colors.Color(1, 0.8, 0.8)  # Light red

def build_soil_analysis_data(ph: float, oc: float) -> list:
    """Build structured data for PDF table"""
    ph_low, ph_high = IDEAL_RANGES["ph"]
    oc_low, oc_high = IDEAL_RANGES["oc"]

    ph_status = interpret_value(ph, ph_low, ph_high)
    oc_status = interpret_value(oc, oc_low, oc_high)

    data = [
        ["Parameter", "Observed Value", "Ideal Range", "Interpretation"],
        ["pH", f"{ph:.2f}", f"{ph_low} – {ph_high}", ph_status],
        ["Organic Carbon (%)", f"{oc:.2f}", f"{oc_low} – {oc_high}", oc_status]
    ]
    
    return data, {"pH": ph_status, "OC": oc_status}

# --------------------------------------------------
# 5. DECISION SCHEMA
# --------------------------------------------------
class RelevanceDecision(BaseModel):
    answerable: bool = Field(description="Is context sufficient")
    confidence: float = Field(description="0–1 confidence score")
    reason: str = Field(description="Decision reasoning")

decision_parser = PydanticOutputParser(
    pydantic_object=RelevanceDecision
)

# --------------------------------------------------
# 6. GRAPH STATE
# --------------------------------------------------
class RAGState(TypedDict):
    ph: float
    oc: float
    soil_data: list
    soil_status: dict
    retrieved_context: str
    decision: Optional[RelevanceDecision]
    summary: str
    recommendations: str

# --------------------------------------------------
# 7. GRAPH NODES
# --------------------------------------------------

# 🔹 RAG NODE
def rag_node(state: RAGState) -> RAGState:
    query = (
        "Ideal soil pH and organic carbon ranges, "
        "soil health interpretation and management practices"
    )

    docs = retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in docs)

    return {
        **state,
        "retrieved_context": context
    }

# 🔹 DECIDER NODE
def decider_node(state: RAGState) -> RAGState:
    prompt = f"""
You are a strict verifier.

Check whether the retrieved context contains
reliable information about:
- Ideal pH range
- Ideal organic carbon range
- Soil management practices

Context:
{state['retrieved_context']}

{decision_parser.get_format_instructions()}
"""

    response = model.invoke([HumanMessage(content=prompt)])
    decision = decision_parser.parse(response.content)

    return {
        **state,
        "decision": decision
    }

# 🔹 RAG ANSWER NODE
def rag_answer_node(state: RAGState) -> RAGState:
    # Generate summary
    summary_prompt = f"""
You are a soil health analyst.

Based on this soil analysis:
- pH: {state['ph']} (Status: {state['soil_status']['pH']})
- Organic Carbon: {state['oc']}% (Status: {state['soil_status']['OC']})

Context from research:
{state['retrieved_context']}

Write a concise 3-4 sentence summary of the current soil condition.
Focus on:
1. Overall soil health status
2. Key concerns or strengths
3. Impact on crop productivity

Do NOT use bullet points. Write in paragraph form.
"""

    summary_response = model.invoke([HumanMessage(content=summary_prompt)])
    
    # Generate recommendations
    rec_prompt = f"""
You are an agricultural advisor.

Based on this soil analysis:
- pH: {state['ph']} (Status: {state['soil_status']['pH']})
- Organic Carbon: {state['oc']}% (Status: {state['soil_status']['OC']})

Context from research:
{state['retrieved_context']}

Provide 3-5 specific, actionable recommendations as bullet points.
Start each recommendation with "•"
Focus on:
- pH correction methods (if needed)
- Organic matter management (if needed)
- Fertilizer adjustments
- Crop selection advice
"""

    rec_response = model.invoke([HumanMessage(content=rec_prompt)])

    return {
        **state,
        "summary": summary_response.content.strip(),
        "recommendations": rec_response.content.strip()
    }

# 🔹 FALLBACK NODE
def fallback_node(state: RAGState) -> RAGState:
    summary_prompt = f"""
You are a soil health expert using general agricultural knowledge.

Based on this soil analysis:
- pH: {state['ph']} (Status: {state['soil_status']['pH']})
- Organic Carbon: {state['oc']}% (Status: {state['soil_status']['OC']})

Write a concise 3-4 sentence summary of the soil condition.
Do NOT use bullet points. Write in paragraph form.
"""

    summary_response = model.invoke([HumanMessage(content=summary_prompt)])
    
    rec_prompt = f"""
Based on general agricultural knowledge, provide 3-5 recommendations for soil with:
- pH: {state['ph']} (Status: {state['soil_status']['pH']})
- Organic Carbon: {state['oc']}% (Status: {state['soil_status']['OC']})

Use bullet points starting with "•"
"""

    rec_response = model.invoke([HumanMessage(content=rec_prompt)])

    return {
        **state,
        "summary": summary_response.content.strip(),
        "recommendations": rec_response.content.strip()
    }

# --------------------------------------------------
# 8. ROUTING LOGIC
# --------------------------------------------------
def route_decision(state: RAGState) -> str:
    return "RAG" if state["decision"].answerable else "FALLBACK"

# --------------------------------------------------
# 9. BUILD GRAPH
# --------------------------------------------------
graph = StateGraph(RAGState)

graph.add_node("rag", rag_node)
graph.add_node("decider", decider_node)
graph.add_node("rag_answer", rag_answer_node)
graph.add_node("fallback", fallback_node)

graph.add_edge(START, "rag")
graph.add_edge("rag", "decider")

graph.add_conditional_edges(
    "decider",
    route_decision,
    {
        "RAG": "rag_answer",
        "FALLBACK": "fallback"
    }
)

graph.add_edge("rag_answer", END)
graph.add_edge("fallback", END)

app = graph.compile()

# --------------------------------------------------
# 10. PDF GENERATION
# --------------------------------------------------
def generate_pdf_report(state: RAGState, location: str = "Farm Location") -> bytes:
    """Generate professional PDF report with proper table formatting"""
    
    pdf_buffer = BytesIO()
    doc = SimpleDocTemplate(
        pdf_buffer, 
        pagesize=A4,
        rightMargin=2*cm,
        leftMargin=2*cm,
        topMargin=3*cm,
        bottomMargin=2*cm
    )
    
    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Title'],
        fontSize=18,
        spaceAfter=12,
        alignment=TA_CENTER,
        textColor=colors.HexColor('#2C3E50')
    )
    
    h2_style = ParagraphStyle(
        'CustomH2',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=10,
        textColor=colors.HexColor('#34495E'),
        spaceBefore=10
    )
    
    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['BodyText'],
        fontSize=10,
        leading=14,
        alignment=TA_JUSTIFY
    )
    
    elements = []
    
    # Logo (if exists)
    if os.path.exists(LOGO_PATH):
        from reportlab.platypus import Image
        elements.append(Image(LOGO_PATH, width=4*cm, height=4*cm))
        elements.append(Spacer(1, 0.3*cm))
    
    # Title
    elements.append(Paragraph("Soil Health Analysis Report", title_style))
    elements.append(Spacer(1, 0.3*cm))
    
    # Metadata
    elements.append(Paragraph(f"<b>Location:</b> {location}", body_style))
    elements.append(Paragraph(f"<b>Generated:</b> {datetime.now().strftime('%B %d, %Y at %H:%M')}", body_style))
    elements.append(Spacer(1, 0.5*cm))
    
    # Section 1: Executive Summary
    elements.append(Paragraph("1. Executive Summary", h2_style))
    elements.append(Paragraph(state['summary'], body_style))
    elements.append(Spacer(1, 0.5*cm))
    
    # Section 2: Soil Parameter Analysis
    elements.append(Paragraph("2. Soil Parameter Analysis", h2_style))
    elements.append(Spacer(1, 0.2*cm))
    
    # Create properly formatted table
    table_data = state['soil_data']
    
    # Create table with proper styling
    table = Table(table_data, colWidths=[4*cm, 3.5*cm, 3.5*cm, 3.5*cm])
    
    # Apply table styles
    table_style = TableStyle([
        # Header row
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#34495E')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('ALIGN', (0, 0), (-1, 0), 'CENTER'),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        
        # Data rows
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('ALIGN', (0, 1), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 1), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 1), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 8),
        
        # Grid
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#BDC3C7')),
        ('BOX', (0, 0), (-1, -1), 2, colors.HexColor('#34495E')),
    ])
    
    # Add conditional formatting based on interpretation
    for i, row in enumerate(table_data[1:], start=1):
        interpretation = row[3]
        bg_color = get_color_for_interpretation(interpretation)
        table_style.add('BACKGROUND', (3, i), (3, i), bg_color)
    
    table.setStyle(table_style)
    elements.append(table)
    elements.append(Spacer(1, 0.5*cm))
    
    # Section 3: Recommendations
    elements.append(Paragraph("3. Management Recommendations", h2_style))
    elements.append(Spacer(1, 0.2*cm))
    
    # Format recommendations
    for line in state['recommendations'].split('\n'):
        line = line.strip()
        if line:
            elements.append(Paragraph(line, body_style))
            elements.append(Spacer(1, 0.1*cm))
    
    elements.append(Spacer(1, 0.5*cm))
    
    # Section 4: Technical Details
    elements.append(Paragraph("4. Analysis Details", h2_style))
    decision_text = f"""
    <b>Data Source:</b> {'RAG-based analysis using research documents' if state['decision'].answerable else 'General agricultural knowledge'}<br/>
    <b>Confidence Level:</b> {state['decision'].confidence:.1%}<br/>
    <b>Decision Reason:</b> {state['decision'].reason}
    """
    elements.append(Paragraph(decision_text, body_style))
    
    # Footer note
    elements.append(PageBreak())
    footer_style = ParagraphStyle(
        'Footer',
        parent=styles['Normal'],
        fontSize=8,
        textColor=colors.grey,
        alignment=TA_CENTER
    )
    elements.append(Spacer(1, 2*cm))
    elements.append(Paragraph(
        "This report is generated using AI-assisted analysis. Please consult with local agricultural experts for specific recommendations.",
        footer_style
    ))
    
    # Build PDF
    doc.build(elements)
    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()

# --------------------------------------------------
# 11. MAIN FUNCTION
# --------------------------------------------------
def generate_soil_report(ph: float, oc: float, location: str = "Farm Location") -> tuple:
    """
    Generate complete soil report with PDF output
    
    Returns:
        tuple: (RAGState, pdf_bytes)
    """
    soil_data, soil_status = build_soil_analysis_data(ph, oc)

    result = app.invoke({
        "ph": ph,
        "oc": oc,
        "soil_data": soil_data,
        "soil_status": soil_status,
        "retrieved_context": "",
        "decision": None,
        "summary": "",
        "recommendations": ""
    })
    
    pdf_bytes = generate_pdf_report(result, location)
    
    return result, pdf_bytes

# --------------------------------------------------
# 12. EXAMPLE USAGE
# --------------------------------------------------
if __name__ == "__main__":
    # Generate report
    result, pdf_data = generate_soil_report(
        ph=5.5,
        oc=0.6,
        location="Maharashtra, India"
    )

    # Print console output
    print("\n" + "="*60)
    print("SOIL HEALTH REPORT - CONSOLE OUTPUT")
    print("="*60)
    
    print("\n📊 SOIL ANALYSIS TABLE")
    print("-" * 60)
    for row in result["soil_data"]:
        print(f"{row[0]:20} | {row[1]:15} | {row[2]:15} | {row[3]:15}")
    
    print("\n📝 EXECUTIVE SUMMARY")
    print("-" * 60)
    print(result["summary"])
    
    print("\n💡 RECOMMENDATIONS")
    print("-" * 60)
    print(result["recommendations"])
    
    print("\n🔍 ANALYSIS DETAILS")
    print("-" * 60)
    print(f"Method: {'RAG-based' if result['decision'].answerable else 'Fallback'}")
    print(f"Confidence: {result['decision'].confidence:.1%}")
    print(f"Reason: {result['decision'].reason}")
    
    # Save PDF
    output_path = "soil_health_report.pdf"
    with open(output_path, "wb") as f:
        f.write(pdf_data)
    
    print(f"\n✅ PDF report saved to: {output_path}")
    print("="*60)