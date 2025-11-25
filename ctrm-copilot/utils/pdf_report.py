from fpdf import FPDF
import os
import datetime

def save_pdf_report(output_path: str,
                    title: str,
                    metadata: dict,
                    charts: list = None,
                    summary_lines: list = None):
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, title, ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 6, f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 6, "Key metrics", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.ln(2)
    for k, v in metadata.items():
        pdf.cell(50, 6, f"{k}", border=0)
        pdf.cell(0, 6, f": {v}", ln=True)
    pdf.ln(4)

    if summary_lines:
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 6, "Copilot Summary", ln=True)
        pdf.set_font("Arial", "", 11)
        pdf.ln(2)
        for line in summary_lines:
            pdf.multi_cell(0, 6, f"- {line}")
        pdf.ln(4)

    if charts:
        for ch in charts:
            if os.path.exists(ch):
                pdf.image(ch, w=180)
                pdf.ln(4)

    pdf.output(output_path)
    return output_path
