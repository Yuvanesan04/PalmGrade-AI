"""Build an evidence-based technical report for student review."""
import csv
import json
from io import BytesIO
from PIL import Image as PILImage
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
NAMES = ["resnet50", "mobilenetv2", "efficientnetb0"]
GREEN = colors.HexColor("#205b39")


def main():
    selection = json.loads((R / "selection.json").read_text(encoding="utf-8"))
    test = json.loads((R / "test_summary.json").read_text(encoding="utf-8"))["models"]
    split = json.loads((ROOT / "manifests" / "split_summary_v1.json").read_text(encoding="utf-8"))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("BodyPG", parent=styles["BodyText"], fontSize=10, leading=15, spaceAfter=8))
    styles.add(ParagraphStyle("TitlePG", parent=styles["Title"], textColor=GREEN, fontSize=27, leading=33))
    styles.add(ParagraphStyle("HeadPG", parent=styles["Heading1"], textColor=GREEN, fontSize=18, leading=22))
    styles.add(ParagraphStyle("SmallPG", parent=styles["BodyText"], fontSize=8, leading=11))
    story = []
    def para(s, style="BodyPG"): story.append(Paragraph(s, styles[style]))
    def head(s): para(s, "HeadPG")
    def gap(n=5): story.append(Spacer(1, n*mm))
    def page(): story.append(PageBreak())
    def table(data, widths):
        t=Table(data, colWidths=[w*mm for w in widths], repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),GREEN),("TEXTCOLOR",(0,0),(-1,0),colors.white),
            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),8),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#edf4ed"),colors.white]),
            ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
        story.append(t); gap(3)
    def picture(path, width, height):
        with PILImage.open(path) as source:
            image=source.convert("RGB")
        iw, ih = image.size
        scale=min(width*mm/iw,height*mm/ih)
        image.thumbnail((max(1,int(iw*scale*180/72)),max(1,int(ih*scale*180/72))), PILImage.Resampling.LANCZOS)
        buffer=BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        buffer.seek(0)
        return Image(buffer, width=iw*scale, height=ih*scale)
    gap(20)
    para("PalmGrade AI", "TitlePG")
    para("Deep Learning-Based Oil Palm Fruit Ripeness Classification for Automated Harvest Quality Grading", "Heading2")
    gap(8)
    para("IMJ41203 Artificial Intelligence | Assignment 2 | UniMAP")
    para("Student name: __________________________ &nbsp;&nbsp; Matric number: __________________")
    para("Individual technical report draft. Review the methods, findings and attribution before submission.")
    gap(8)
    head("1. Problem and objectives")
    para("Manual ripeness grading can vary with lighting, visual similarity and human judgement. This study investigates image classification as decision support for consistent grading of oil palm fruit bunches.")
    para("The objectives are to implement three ImageNet transfer learning models, compare their performance and computational efficiency, and provide an interactive inference dashboard.")
    para("The system predicts one of five visual ripeness classes from a single image. Internal quality and field-wide performance require additional evidence.")
    page()
    head("2. Dataset and preparation")
    para("The Mendeley Data version 1 dataset contains 4,728 local RGB JPEG images at 256 x 256 pixels. Labels are inferred from class folders. The source is licensed CC BY 4.0.")
    classes=list(split["split_counts"]["train"])
    table([["Class","Train","Validation","Test"]]+[[c[1:],*[str(split["split_counts"][s][c]) for s in ("train","validation","test")]] for c in classes],[55,35,40,35])
    para("All images decoded successfully. The supplied split contained visually near-identical bunch views across partitions. A versioned manifest groups exact hashes, close difference hashes and adjacent SIFT matches before approximate stratified assignment.")
    para("The groups are inferred. The dataset has no verified fruit identifiers, so residual overlap remains possible. The new test partition was reserved for final evaluation after validation selection.")
    sample=ROOT/"docs"/"figures"/"class_samples.png"
    if sample.exists():
        story.append(picture(sample,165,44)); para("Figure 1. Examples from the five classes. Source: Kamal et al., CC BY 4.0.", "SmallPG")
    para("Images are resized to 224 x 224. Training uses horizontal flips, small rotations and zoom. Colour augmentation is omitted because colour contributes to ripeness grading.")
    page()
    head("3. Proposed solution and implementation")
    para("The pipeline decodes RGB images, applies backbone-specific preprocessing and passes features through global average pooling, dropout and a five-class softmax head.")
    table([["Backbone","Design rationale"],["ResNet50","Residual connections provide a deep feature extractor."],
           ["MobileNetV2","Inverted residuals and depthwise convolutions support efficient inference."],
           ["EfficientNetB0","Compound scaling balances depth, width and resolution."]],[42,123])
    para("ImageNet weights initialise each backbone. The classification head is trained with the backbone frozen, then the final 30% of backbone layers are eligible for fine-tuning. Batch-normalisation layers remain frozen.")
    para("All three runs used seed 42, batch size 16, up to 5 head epochs and 15 fine-tuning epochs, Adam learning rates 0.001 and 0.00001, dropout 0.3 and early stopping patience 10. The 20-epoch cap and batch size were chosen for the local 4 GB GPU.")
    para("Sparse categorical cross-entropy matches integer class labels. Validation loss selects checkpoints within each stage. Validation macro F1 selects the final backbone, with mean latency as a tie-breaker.")
    para("ResNet50 applies its application preprocessing, MobileNetV2 scales inputs to [-1, 1], and EfficientNetB0 uses its built-in rescaling. Model inputs remain RGB values in [0, 255].")
    page()
    head("4. Performance and comparison")
    para("The same 709-image test partition was evaluated after validation-based selection. Latency is measured on a warmed single-image model call with output transfer, excluding decoding.")
    table([["Model","Accuracy","Macro F1","Weighted F1","Mean ms","MiB"]]+[
        [n,f"{test[n]['accuracy']:.3f}",f"{test[n]['macro']['f1-score']:.3f}",
         f"{test[n]['weighted']['f1-score']:.3f}",f"{selection['validation'][n]['latency']['mean_ms']:.1f}",
         f"{test[n]['saved_bytes']/2**20:.1f}"] for n in NAMES],[43,24,25,29,23,21])
    para(f"Validation selected <b>{escape(selection['selected'])}</b>. The selection rule used validation macro F1, then mean latency.")
    table([["Model","Macro P/R","Weighted P/R","QWK","Ordinal MAE","Parameters"]]+[
        [n,f"{test[n]['macro']['precision']:.3f}/{test[n]['macro']['recall']:.3f}",
         f"{test[n]['weighted']['precision']:.3f}/{test[n]['weighted']['recall']:.3f}",
         f"{test[n]['quadratic_weighted_kappa']:.3f}",f"{test[n]['ordinal_mae']:.3f}",
         f"{test[n]['parameters']:,}"] for n in NAMES],[37,29,32,19,25,28])
    for n in NAMES:
        cm=test[n]["confusion_matrix"]
        adjacent=sum(cm[i][j] for i in range(5) for j in range(5) if abs(i-j)==1)
        errors=sum(cm[i][j] for i in range(5) for j in range(5) if i!=j)
        para(f"{n}: {adjacent} of {errors} errors fall between neighbouring classes.")
    para("ResNet50 achieved the strongest validation macro F1 and test accuracy. It required more parameters and a larger checkpoint. The local warmed benchmark measured 52.8 ms for ResNet50, 66.0 ms for MobileNetV2 and 114.6 ms for EfficientNetB0.")
    para("Partially Ripe was the lowest-recall class for ResNet50 (0.810), MobileNetV2 (0.664) and EfficientNetB0 (0.673). ResNet50 confused 32 Partially Ripe images with Fully Ripe.")
    para("ResNet50 and MobileNetV2 validation loss rose after their best fine-tuning epoch, suggesting late overfitting. EfficientNetB0 achieved its lowest validation loss at the final epoch.")
    para("Per-class reports and average precision are recorded in test_summary.json. The benchmark excludes image decoding and reflects the local RTX 3050 Laptop GPU environment.")
    for n in NAMES:
        page(); head(f"5. Evidence - {n}")
        story.append(picture(R/f"{n}_training.png",160,55))
        para("Training and validation curves", "SmallPG")
        pair=Table([[picture(R/f"{n}_confusion.png",82,72),picture(R/f"{n}_pr.png",82,72)]],
                   colWidths=[80*mm,80*mm],hAlign="LEFT")
        story.append(pair)
        para("Test confusion matrix and one-vs-rest precision-recall curves", "SmallPG")
        story.append(picture(R/f"{n}_examples.png",160,65))
        para("Correct predictions above, incorrect predictions below", "SmallPG")
    page()
    head("6. Dashboard and deployment")
    para("The Streamlit dashboard accepts uploads and camera captures, previews the image, and runs the selected model. It displays the predicted class, confidence, inference time and class probabilities. Invalid images and low-confidence predictions receive warnings.")
    para("A browser dashboard also runs the selected model through ONNX Runtime Web. Its input images stay in the browser.")
    deployment=ROOT/"docs"/"deployment_url.txt"
    if deployment.exists():
        url=escape(deployment.read_text(encoding="utf-8-sig").strip())
        para(f'Dashboard: <link href="{url}">{url}</link>')
    else: para("Public deployment URL is pending. Follow the repository deployment instructions.")
    para('Repository: <link href="https://github.com/Yuvanesan04/PalmGrade-AI">https://github.com/Yuvanesan04/PalmGrade-AI</link>')
    head("7. Conclusion and limitations")
    para(f"The validation-selected model was {escape(selection['selected'])}. The recorded comparison provides evidence for a practical choice under the measured hardware and training budget. Further testing on independently identified bunches and new farms is recommended.")
    para("The inferred groups may miss repeated views. Class frequencies differ, and visual confidence may be poorly calibrated. The dashboard supports human grading and cannot establish internal quality.")
    head("References and contribution")
    para("Kamal, I. M., et al. (2024). An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading, version 1. DOI 10.17632/424y96m6sw.1. CC BY 4.0.")
    para("TensorFlow. Keras Applications documentation. https://keras.io/api/applications/")
    para("AI assistance was used for implementation, auditing, experiment automation and preparation of this draft. The student should independently review the code, verify the findings and acknowledge assistance under course rules.")
    out=ROOT/"docs"/"PalmGrade_Technical_Report.pdf"
    def footer(canvas, doc):
        canvas.setFont("Helvetica",8); canvas.setFillColor(GREEN)
        canvas.drawString(20*mm,12*mm,"PalmGrade AI | Technical report draft")
        canvas.drawRightString(190*mm,12*mm,str(doc.page))
    doc=SimpleDocTemplate(str(out), pagesize=(210*mm,297*mm), leftMargin=20*mm,rightMargin=20*mm,
                          topMargin=18*mm,bottomMargin=20*mm)
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(out)

if __name__=="__main__": main()

