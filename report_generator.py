import io
import os
import hashlib
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, HRFlowable, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY


def generate_pdf_report(result_data, image_path, original_filename="MRI_Scan.jpg", heatmap_path=None):
    """
    Generates a professional medical diagnostic PDF report using ReportLab.
    
    Args:
        result_data (dict): Output from predict_tumor with keys:
            diagnosis, confidence, status_type, status_label, explanation, breakdown, is_inconclusive
        image_path (str): Filepath of the analyzed MRI scan
        original_filename (str): Name of the scan file for display in report
        heatmap_path (str, optional): Filepath of the Grad-CAM heatmap overlay
        
    Returns:
        io.BytesIO: Buffer containing the PDF binary data
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    # Color Palette
    primary_color = colors.HexColor("#1e3a8a")     # Deep Medical Navy
    accent_blue = colors.HexColor("#2563eb")       # Medical Blue
    neutral_dark = colors.HexColor("#1e293b")      # Slate 800
    neutral_light = colors.HexColor("#f8fafc")     # Slate 50
    border_color = colors.HexColor("#cbd5e1")      # Slate 300
    text_muted = colors.HexColor("#64748b")        # Slate 500

    # Status-specific accent colors
    status_type = result_data.get('status_type', 'success')
    if status_type == 'danger':
        status_bg = colors.HexColor("#fef2f2")
        status_border = colors.HexColor("#dc2626")
        status_text = colors.HexColor("#991b1b")
    elif status_type == 'warning':
        status_bg = colors.HexColor("#fffbeb")
        status_border = colors.HexColor("#d97706")
        status_text = colors.HexColor("#92400e")
    else:
        status_bg = colors.HexColor("#f0fdf4")
        status_border = colors.HexColor("#059669")
        status_text = colors.HexColor("#166534")

    # Typography styles
    styles = getSampleStyleSheet()

    header_title_style = ParagraphStyle(
        'HeaderTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=primary_color,
        spaceAfter=2
    )

    header_sub_style = ParagraphStyle(
        'HeaderSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=12,
        textColor=text_muted
    )

    meta_label_style = ParagraphStyle(
        'MetaLabel',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=neutral_dark
    )

    meta_val_style = ParagraphStyle(
        'MetaVal',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=11,
        textColor=neutral_dark
    )

    section_heading_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=15,
        textColor=primary_color,
        spaceBefore=8,
        spaceAfter=4
    )

    finding_title_style = ParagraphStyle(
        'FindingTitle',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=16,
        leading=20,
        textColor=status_text,
        spaceAfter=2
    )

    finding_desc_style = ParagraphStyle(
        'FindingDesc',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13,
        textColor=neutral_dark
    )

    confidence_big_style = ParagraphStyle(
        'ConfidenceBig',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=22,
        leading=24,
        textColor=status_text,
        alignment=TA_RIGHT
    )

    confidence_sub_style = ParagraphStyle(
        'ConfidenceSub',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=10,
        textColor=status_text,
        alignment=TA_RIGHT
    )

    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=12,
        textColor=colors.white
    )

    table_cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=11,
        textColor=neutral_dark
    )

    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=neutral_dark
    )

    disclaimer_style = ParagraphStyle(
        'DisclaimerText',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=7.5,
        leading=10,
        textColor=text_muted,
        alignment=TA_JUSTIFY
    )

    story = []

    # 1. Header with branding & system info
    now = datetime.now()
    timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")
    report_id = f"NS-{now.strftime('%Y%m%d')}-{hashlib.md5(original_filename.encode()).hexdigest()[:6].upper()}"

    header_left = [
        Paragraph("NEUROSCAN AI DIAGNOSTIC SYSTEM", header_title_style),
        Paragraph("Automated Deep Learning Magnetic Resonance Imaging (MRI) Assessment", header_sub_style),
        Spacer(1, 3),
        Paragraph("Department of Neuro-Oncology & Radiologic Artificial Intelligence", header_sub_style)
    ]

    header_right = [
        Paragraph(f"<b>Report ID:</b> {report_id}", ParagraphStyle('RId', parent=meta_val_style, alignment=TA_RIGHT)),
        Paragraph(f"<b>Date:</b> {timestamp_str}", ParagraphStyle('RDate', parent=meta_val_style, alignment=TA_RIGHT)),
        Paragraph("<b>Status:</b> Completed (Calibrated)", ParagraphStyle('RSt', parent=meta_val_style, alignment=TA_RIGHT, textColor=accent_blue))
    ]

    header_table = Table([[header_left, header_right]], colWidths=[360, 180])
    header_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (-1, -1), 0),
        ('TOPPADDING', (0, 0), (-1, -1), 0),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(header_table)

    story.append(HRFlowable(width="100%", thickness=1.5, color=primary_color, spaceAfter=8, spaceBefore=2))

    # 2. Metadata / Patient & Scan Details
    meta_data = [
        [
            Paragraph("Scan Filename:", meta_label_style),
            Paragraph(os.path.basename(original_filename), meta_val_style),
            Paragraph("Modality:", meta_label_style),
            Paragraph("Brain MRI (Axial/Coronal T1/T2)", meta_val_style)
        ],
        [
            Paragraph("AI Architecture:", meta_label_style),
            Paragraph("Deep CNN Classifier (Softmax + Temp Scaling)", meta_val_style),
            Paragraph("Diagnostic Focus:", meta_label_style),
            Paragraph("Glioma / Meningioma / Pituitary / Normal", meta_val_style)
        ]
    ]

    meta_table = Table(meta_data, colWidths=[90, 180, 100, 170])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), neutral_light),
        ('BOX', (0, 0), (-1, -1), 0.5, border_color),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # 3. Primary Finding Card
    finding_left = [
        Paragraph("PRIMARY DIAGNOSTIC FINDING", ParagraphStyle('FSub', parent=meta_label_style, textColor=status_text, fontSize=8)),
        Spacer(1, 2),
        Paragraph(result_data.get('diagnosis', 'Unknown'), finding_title_style),
        Spacer(1, 4),
        Paragraph(result_data.get('explanation', ''), finding_desc_style),
    ]

    finding_right = [
        Paragraph("CONFIDENCE", ParagraphStyle('CLbl', parent=confidence_sub_style, fontSize=7.5)),
        Paragraph(f"{result_data.get('confidence', '0')}%", confidence_big_style),
        Spacer(1, 2),
        Paragraph(result_data.get('status_label', 'Evaluated'), confidence_sub_style),
    ]

    finding_table = Table([[finding_left, finding_right]], colWidths=[410, 130])
    finding_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), status_bg),
        ('BOX', (0, 0), (-1, -1), 1.5, status_border),
        ('TOPPADDING', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
        ('LEFTPADDING', (0, 0), (-1, -1), 12),
        ('RIGHTPADDING', (0, 0), (-1, -1), 12),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(finding_table)
    story.append(Spacer(1, 10))

    # 4. Side-by-side: Analyzed MRI Image + Differential Breakdown
    story.append(Paragraph("EVALUATION & DIFFERENTIAL PROBABILITY BREAKDOWN", section_heading_style))

    has_heatmap = bool(heatmap_path and os.path.exists(heatmap_path))

    # Caption style helper
    img_cap_style = ParagraphStyle(
        'ImgCaption',
        parent=meta_val_style,
        fontSize=7,
        leading=9,
        alignment=TA_CENTER,
        textColor=text_muted
    )

    if has_heatmap:
        # Dual-image layout: Original MRI (120x120) + Grad-CAM Heatmap (120x120)
        try:
            img_mri = Image(image_path, width=120, height=120)
        except Exception:
            img_mri = Paragraph("<i>Image preview error</i>", table_cell_style)

        try:
            img_heat = Image(heatmap_path, width=120, height=120)
        except Exception:
            img_heat = Paragraph("<i>Heatmap error</i>", table_cell_style)

        img_block = [
            img_mri,
            Spacer(1, 3),
            Paragraph("<b>Figure 1:</b> Input MRI Scan", img_cap_style)
        ]

        heat_block = [
            img_heat,
            Spacer(1, 3),
            Paragraph("<b>Figure 2:</b> Grad-CAM Heatmap", img_cap_style)
        ]

        # Compact differential table
        diff_col_widths = [120, 60, 100]
        total_col_widths = [130, 130, 280]
    else:
        # Single-image layout
        try:
            img_mri = Image(image_path, width=175, height=175)
        except Exception:
            img_mri = Paragraph("<i>Image preview unavailable</i>", table_cell_style)

        img_block = [
            img_mri,
            Spacer(1, 4),
            Paragraph("<b>Figure 1:</b> Analyzed Brain MRI Scan", img_cap_style)
        ]
        heat_block = None
        diff_col_widths = [150, 75, 115]
        total_col_widths = [195, 345]

    # Differential Probability Table
    prob_rows = [
        [
            Paragraph("Pathology / Class", table_header_style),
            Paragraph("Probability", ParagraphStyle('THP', parent=table_header_style, alignment=TA_CENTER)),
            Paragraph("Assessment", table_header_style)
        ]
    ]

    breakdown = result_data.get('breakdown', [])
    for idx, item in enumerate(breakdown):
        p_val = item.get('prob_num', 0)
        p_str = f"{item.get('probability', '0')}%"
        name = item.get('name', item.get('key', ''))

        if p_val >= 70.0:
            assessment = "Strong Indicator"
        elif p_val >= 35.0:
            assessment = "Moderate Indicator"
        elif p_val >= 10.0:
            assessment = "Low Probability"
        else:
            assessment = "Unlikely"

        is_top = (idx == 0)
        cell_style = table_cell_bold if is_top else table_cell_style

        prob_rows.append([
            Paragraph(name, cell_style),
            Paragraph(p_str, ParagraphStyle('TP', parent=cell_style, alignment=TA_CENTER)),
            Paragraph(assessment, cell_style)
        ])

    diff_table = Table(prob_rows, colWidths=diff_col_widths)
    diff_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), primary_color),
        ('ALIGN', (1, 0), (1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, border_color),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 5),
        ('RIGHTPADDING', (0, 0), (-1, -1), 5),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, neutral_light]),
    ]))

    # Combine imagery and differential table side by side
    if has_heatmap:
        row_content = [img_block, heat_block, diff_table]
    else:
        row_content = [img_block, diff_table]

    side_by_side = Table([row_content], colWidths=total_col_widths)
    side_by_side.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (-1, -1), 0),
        ('TOPPADDING', (0, 0), (-1, -1), 0),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
    ]))
    story.append(side_by_side)
    story.append(Spacer(1, 10))

    # 5. Technical Calibration & Radiologic Notes
    story.append(Paragraph("TECHNICAL METHODOLOGY & CALIBRATION NOTES", section_heading_style))
    calibration_notes = (
        "This inference uses a calibrated softmax distribution (temperature-scaled at T=2.0) to safeguard "
        "against neural network overconfidence in clinical settings. Confidence ceiling is capped at 98.8%. "
        "Scans presenting normalized Shannon entropy > 0.80 or insufficient differential margin are flagged "
        "as inconclusive or out-of-distribution (e.g., non-glioma/meningioma/pituitary neoplasms or scan artifacts)."
    )
    story.append(Paragraph(calibration_notes, finding_desc_style))
    story.append(Spacer(1, 12))

    # 6. Radiologist Sign-off and Disclaimer (in KeepTogether to avoid awkward page breaks)
    signoff_data = [
        [
            Paragraph("<b>Automated AI Verification:</b> Validated", meta_val_style),
            Paragraph("<b>Reviewing Radiologist:</b> ___________________________", meta_val_style),
        ],
        [
            Paragraph("<b>Algorithm Version:</b> NeuroScan v2.4-CAD", meta_val_style),
            Paragraph("<b>Signature & Date:</b> ___________________________", meta_val_style),
        ]
    ]
    signoff_table = Table(signoff_data, colWidths=[270, 270])
    signoff_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (-1, -1), 0),
    ]))

    disclaimer_text = (
        "<b>CLINICAL DECISION SUPPORT DISCLAIMER:</b> This computer-aided detection (CAD) diagnostic report was generated "
        "by an artificial intelligence deep learning model for investigational and clinical decision support purposes only. "
        "It does not constitute a standalone medical diagnosis. Definitive diagnosis, histological grading, and treatment planning "
        "must be determined by a certified physician, radiologist, or multidisciplinary neuro-oncology team in correlation with "
        "complete clinical history, anatomical landmarks, and histological biopsy."
    )

    footer_block = KeepTogether([
        HRFlowable(width="100%", thickness=0.8, color=border_color, spaceAfter=6, spaceBefore=4),
        signoff_table,
        Spacer(1, 6),
        Paragraph(disclaimer_text, disclaimer_style),
        Spacer(1, 4),
        Paragraph("CONFIDENTIAL MEDICAL DOCUMENT • GENERATED BY NEUROSCAN AI CAD PLATFORM", ParagraphStyle('Conf', parent=disclaimer_style, alignment=TA_CENTER, fontSize=7, textColor=text_muted))
    ])
    story.append(footer_block)

    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer
