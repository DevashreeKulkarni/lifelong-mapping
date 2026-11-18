from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf" / "PointsintheCloud-Mid.pdf"
FIG = ROOT / "results" / "figures"
SESSIONS = ROOT / "sessions"

pdfmetrics.registerFont(TTFont("LiberationSerif", "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"))
pdfmetrics.registerFont(TTFont("LiberationSerif-Bold", "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"))
pdfmetrics.registerFont(TTFont("LiberationSerif-Italic", "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"))
pdfmetrics.registerFont(TTFont("LiberationSans", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"))
pdfmetrics.registerFont(TTFont("LiberationSans-Bold", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#C9CDD2"))
    canvas.setLineWidth(0.35)
    canvas.line(2 * cm, 1.35 * cm, A4[0] - 2 * cm, 1.35 * cm)
    canvas.setFont("LiberationSans", 8)
    canvas.setFillColor(colors.HexColor("#50555A"))
    canvas.drawString(2 * cm, 0.92 * cm, "Points in the Cloud  |  Mobile Robotics")
    canvas.drawRightString(A4[0] - 2 * cm, 0.92 * cm, str(doc.page))
    canvas.restoreState()


def p(text, style):
    return Paragraph(text, style)


def scaled_image(path, width):
    im = Image(str(path))
    ratio = im.imageHeight / im.imageWidth
    im.drawWidth = width
    im.drawHeight = width * ratio
    return im


def build():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.65 * cm,
        bottomMargin=1.65 * cm,
        title="Lifelong Mapping with Stability Aware Relocalisation and Change Detection",
        author="Points in the Cloud",
        subject="Mobile Robotics Mid Semester Report",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="report", frames=[frame], onPage=footer)])

    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontName="LiberationSerif",
        fontSize=10.6,
        leading=13.2,
        alignment=TA_JUSTIFY,
        textColor=colors.black,
        spaceAfter=5.5,
    )
    small = ParagraphStyle("Small", parent=body, fontSize=9.1, leading=11.2, spaceAfter=3)
    refs = ParagraphStyle("Refs", parent=body, fontSize=8.4, leading=10.2, leftIndent=13, firstLineIndent=-13, spaceAfter=4)
    title = ParagraphStyle(
        "Title",
        parent=styles["Title"],
        fontName="LiberationSans-Bold",
        fontSize=20,
        leading=24,
        alignment=TA_CENTER,
        textColor=colors.black,
        spaceAfter=9,
    )
    subtitle = ParagraphStyle("Subtitle", parent=body, fontName="LiberationSans", fontSize=11.5, leading=14, alignment=TA_CENTER)
    h1 = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontName="LiberationSans-Bold",
        fontSize=14,
        leading=17,
        textColor=colors.black,
        spaceBefore=7,
        spaceAfter=5,
        keepWithNext=True,
    )
    h2 = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontName="LiberationSans-Bold",
        fontSize=11.5,
        leading=14,
        textColor=colors.black,
        spaceBefore=5,
        spaceAfter=3,
        keepWithNext=True,
    )
    caption = ParagraphStyle("Caption", parent=small, fontName="LiberationSans", fontSize=8.2, leading=10, alignment=TA_CENTER, spaceBefore=3)
    bullet = ParagraphStyle("Bullet", parent=body, leftIndent=14, firstLineIndent=-8, bulletIndent=2, spaceAfter=3)
    table_cell = ParagraphStyle(
        "TableCell", parent=small, fontName="LiberationSans", fontSize=7.7, leading=9.2,
        alignment=TA_LEFT, spaceAfter=0,
    )
    table_head = ParagraphStyle(
        "TableHead", parent=table_cell, fontName="LiberationSans-Bold",
        textColor=colors.black,
    )
    contents_group = ParagraphStyle(
        "ContentsGroup", parent=table_cell, fontName="LiberationSans-Bold",
        fontSize=7.5, leading=8.8,
    )

    def wrap_table(rows):
        return [
            [p(str(value), table_head if row_index == 0 else table_cell) for value in row]
            for row_index, row in enumerate(rows)
        ]

    table_style = TableStyle([
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
        ("FONTNAME", (0, 0), (-1, 0), "LiberationSans-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "LiberationSans"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("LEADING", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.55, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ])

    story = []

    # Page 1
    story += [Spacer(1, 0.10 * inch), p("Lifelong Mapping with Stability Aware Relocalisation and Change Detection", title)]
    story += [p("Mobile Robotics Mid Semester Report", subtitle), p("Points in the Cloud", subtitle), p("November 2026", subtitle), Spacer(1, 0.08 * inch)]
    story += [p("Contents", h2)]
    contents_rows = [
        [p("Part", table_head), p("Section", table_head), p("Page", table_head)],
        [p("Project framing", contents_group), p("1  Problem Statement", table_cell), p("1", table_cell)],
        [p("", table_cell), p("2  Related Work", table_cell), p("2", table_cell)],
        [p("System development", contents_group), p("3  System Design and Method", table_cell), p("3", table_cell)],
        [p("", table_cell), p("4  Progress to Date", table_cell), p("4", table_cell)],
        [p("Evaluation and closure", contents_group), p("5  Evaluation Results", table_cell), p("5", table_cell)],
        [p("", table_cell), p("6  Limitations and Failure Analysis", table_cell), p("6", table_cell)],
        [p("", table_cell), p("7  Remaining Work Timeline", table_cell), p("6", table_cell)],
        [p("", table_cell), p("8  Conclusion", table_cell), p("6", table_cell)],
        [p("Back matter", contents_group), p("References", table_cell), p("7", table_cell)],
    ]
    contents_table = Table(contents_rows, colWidths=[1.45 * inch, 4.35 * inch, 0.4 * inch])
    contents_table.setStyle(TableStyle([
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
        ("GRID", (0, 0), (-1, -1), 0.55, colors.black),
        ("SPAN", (0, 1), (0, 2)),
        ("SPAN", (0, 3), (0, 4)),
        ("SPAN", (0, 5), (0, 8)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (2, 0), (2, -1), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    story += [contents_table, Spacer(1, 2)]
    story += [p("Abstract", h1)]
    story += [p(
        "Indoor maps become stale when furniture moves, doors change state, or new objects appear. We are developing an RGB-D lifelong mapping system that preserves a compact reference map across sessions while supporting cold-start relocalisation and explicit change detection. The current pipeline records controlled multi-session data in Habitat-Sim, fuses each session into a sparse TSDF map, retrieves candidate places with SALAD, estimates pose with SuperPoint-LightGlue correspondences and PnP-RANSAC, verifies poses using depth consistency, and detects added or removed objects by testing observed free space. On the four ReplicaCAD sessions distributed in the project release, the relocaliser succeeds on 79% of 63 sampled queries and reduces harmful wrong poses from 10% to 3% with depth verification. Change detection finds seven of eight simulated changes without false alarms. Transfer to the RRC ground-floor lab has produced two RealSense D455 maps: RS1 tracks all 470 frames over 11.74 m and reconstructs 335,989 mesh vertices, while RS2 tracks all 491 frames over 13.03 m and reconstructs 406,031 vertices. The remaining work is real-world relocalisation and change evaluation, stability-aware map update, and a controlled ablation of error propagation.",
        body,
    )]
    story += [p("1 Problem Statement", h1)]
    story += [p(
        "Given a reference RGB-D map and a later session with no initial pose, the system must estimate the camera pose in the reference frame, identify persistent scene changes, and update only the affected map regions. The map should remain geometrically consistent and bounded in size across repeated visits. A returned pose is considered successful when translation error is at most 10 cm and rotation error is at most 5 degrees; an incorrect accepted pose is more harmful than a refusal because it can corrupt change detection and subsequent map updates.", body)]
    story += [p("1.1 Motivation and Contributions", h2)]
    for item in [
        "Camera-based indoor operation with a RealSense D455 and a CPU-capable software stack, rather than dependence on a 3D LiDAR or a high-end GPU.",
        "An end-to-end evaluation in which relocalisation, change detection, and map maintenance are measured together instead of assuming perfect upstream estimates.",
        "Depth-based verification that rejects physically inconsistent relocalisation hypotheses and an observation-aware free-space test that does not confuse unobserved regions with removals.",
        "A per-voxel stability field, under implementation, that will allow persistent regions to receive more weight during pose verification and map update.",
    ]:
        story.append(p("• " + item, bullet))
    story.append(PageBreak())

    # Page 2
    story += [p("2 Related Work", h1)]
    story += [p("2.1 Lifelong Mapping and Persistence", h2)]
    story += [p(
        "Long-term mapping methods represent temporal change at different granularities. Biber and Duckett maintain maps at multiple adaptation rates [3], while FreMEn models periodic occupancy changes per cell [4]. LT-mapper separates alignment, change detection, and update into modules [5], and ELite propagates a soft ephemerality estimate through a LiDAR mapping system [6]. Our design adopts the modular structure and a soft stability estimate, but targets RGB-D sensing and explicitly measures cold-start relocalisation before any cross-session update.", body)]
    story += [p("2.2 Map Representation", h2)]
    story += [p(
        "TSDF fusion averages repeated depth observations into a smooth implicit surface [7, 8]. This representation is well suited to RealSense data because each voxel stores both a signed distance and an observation weight. Sparse voxel block hashing avoids allocating empty space, and the extracted mesh supports geometric comparison. OctoMap provides probabilistic free, occupied, and unknown states [9], but its octree surface is less suitable for the fine geometric differences needed here. We therefore use a sparse TSDF for surface reconstruction and consult raw depth rays when explicit free-space evidence is required.", body)]
    story += [p("2.3 Cold Start Relocalisation", h2)]
    story += [p(
        "Hierarchical localisation first retrieves likely places and then estimates metric pose [10]. SALAD supplies a DINOv2-based global descriptor that is tolerant of viewpoint and appearance changes [11]. SuperPoint detects repeatable local features [12], and LightGlue matches them efficiently [13]. We lift reference keypoints to 3D using depth, solve 3D-2D pose with EPnP inside RANSAC [14], refine it by nonlinear least squares, and verify it using depth consistency. ICP [15] remains planned as a final refinement for cases where the recovered pose is near the solution but offset along a weakly textured surface.", body)]
    story += [p("2.4 Change Detection and Map Update", h2)]
    story += [p(
        "Prior dense RGB-D systems compare TSDFs to maintain a consistent reconstruction [17]. DUFOMap uses observed free space to distinguish dynamic occupancy [18], while POCD updates object-level beliefs probabilistically [19]. Khronos separates motion within a session from changes across sessions [20]. Our current detector follows the same physical principle: a surface counts as removed only when later depth rays demonstrably pass through its former location. Self-consistency filtering suppresses mesh fringes, and connected components convert changed points into object-level detections. The next stage will combine these observations across sessions through a stability posterior instead of committing after one observation.", body)]
    story += [p("2.5 Project Viability", h2)]
    story += [p(
        "Every stage uses an established method with CPU implementations: RTAB-Map for within-session tracking [1], Open3D-style sparse TSDF fusion, learned retrieval and matching for relocalisation, and geometric ray tests for change detection. The project contribution is the integration and cross-session evaluation of these stages under controlled scene changes, followed by a transfer to real RGB-D recordings.", body)]
    story.append(PageBreak())

    # Page 3
    story += [p("3 System Design and Method", h1)]
    data = [
        ["Stage", "Input", "Method", "Output"],
        ["Within-session tracking", "RGB-D sequence", "RTAB-Map F2M odometry, loop closure, graph optimisation", "6-DoF poses and keyframes"],
        ["Session map", "Depth, colour, poses", "Sparse 2 cm TSDF fusion and surface extraction", "Mesh, weighted TSDF"],
        ["Cold-start relocalisation", "Query RGB-D, reference keyframes", "SALAD top-5, SuperPoint-LightGlue, EPnP-RANSAC, LM", "Candidate camera pose"],
        ["Pose verification", "Candidate pose and depth", "3D depth consistency; reject below 0.80", "Accepted pose or refusal"],
        ["Change detection", "Aligned session observations", "Self-filter, see-through ray test, 5 cm clustering", "Added and removed objects"],
        ["Map update", "Changes and stability", "Edit changed regions and update voxel evidence", "Reference map for next session"],
    ]
    t = Table(wrap_table(data), colWidths=[1.10 * inch, 1.28 * inch, 2.45 * inch, 1.25 * inch], repeatRows=1)
    t.setStyle(table_style)
    story += [t, Spacer(1, 5)]
    story += [p("3.1 Tracking and Mapping", h2)]
    story += [p(
        "RTAB-Map estimates a camera-to-world transformation for each frame from visual odometry and closes loops with a bag-of-words place recogniser [1, 2]. The resulting trajectory drives sparse TSDF integration. Each active voxel stores signed distance, confidence weight, and colour. For real D455 recordings, depth is limited to 3 m, discontinuities larger than 8 cm are masked, and mesh extraction requires at least three supporting observations. Connected-component pruning and Taubin smoothing remove small islands and staircase artefacts without materially shrinking objects. A two-stage trajectory and floor-plane alignment corrects handheld camera tilt before fusion.", body)]
    story += [p("3.2 Cold Start Relocalisation", h2)]
    story += [p(
        "The reference database samples every third S1 frame, producing 170 keyframes. SALAD retrieves five candidates. SuperPoint and LightGlue establish local correspondences; reference pixels are lifted into world coordinates with their depth and stored pose. EPnP-RANSAC runs for up to 2,000 iterations with a 4 pixel threshold and requires at least 15 inliers, after which Levenberg-Marquardt refinement minimises reprojection error. Verification projects query depth into the candidate reference view. Surfaces within 5 cm are consistent, points in front of a surface are violations, and occluded points are ignored. The highest-consistency candidate is accepted only at 0.80 or above.", body)]
    story += [p("3.3 Change Detection", h2)]
    story += [p(
        "A TSDF surface point must first agree with at least two depth frames from its own session and be seen through in fewer than 10% of its observations. For a reference point to be removed, query rays must pass at least 4 cm behind it in at least three frames and in 80% of observing views; the added-object test is symmetric. A nearest-depth check over a 3 by 3 image window reduces silhouette errors. Changed points are grouped on a 5 cm grid with one-cell dilation, and clusters smaller than 150 points or 10 cm are discarded.", body)]
    story += [p("3.4 Stability Aware Update", h2)]
    story += [p(
        "The planned map state augments each voxel with a Beta-style stability estimate. Repeated agreement increases confidence that a region is persistent; repeated, verified disagreement lowers it. Pose verification will weight stable geometry more heavily, while map update will replace only changed regions and retire keyframes whose views are no longer current. This prevents repeated visits from continually growing the map.", body)]
    story.append(PageBreak())

    # Page 4
    story += [p("4 Progress to Date", h1)]
    story += [p("4.1 Multi Session Simulation Dataset", h2)]
    story += [p(
        "The Habitat-Sim recorder uses ReplicaCAD apartment apt_0 with a 640 by 480 RGB-D camera at 1.2 m height and 90 degree horizontal field of view. Session-specific trajectories start from different poses and contain panoramic turns at spread waypoints. The released archive contains four sessions totalling 2,035 frames; all pass pose, depth, overlap, and ground-truth visibility checks. S1 is the reference; S1b changes only the path; S2 and S3 contain distinct object additions and removals.", body)]
    data = [
        ["Session", "Frames", "Role", "Ground truth changes"],
        ["S1", "510", "Reference", "None"],
        ["S1b", "470", "Unchanged control", "None"],
        ["S2", "523", "Changed session", "1 removed and 3 added"],
        ["S3", "532", "Held-out changed session", "2 removed and 2 added"],
    ]
    t = Table(wrap_table(data), colWidths=[0.75 * inch, 0.72 * inch, 1.65 * inch, 2.85 * inch], repeatRows=1)
    t.setStyle(table_style)
    story += [t, Spacer(1, 7)]
    story += [p("4.2 RRC Ground-Floor Lab Mapping", h2)]
    story += [p(
        "Two handheld RealSense D455 sessions were recorded in the RRC ground-floor lab and processed through the same RTAB-Map and TSDF backend. Increasing the number of visual features, lowering the minimum inlier count, correcting floor alignment, limiting depth to 3 m, and filtering depth discontinuities produced complete tracked trajectories in both sessions. The measurements below were recomputed from the downloaded session artefacts by the project notebook.", body)]
    data = [
        ["Session", "Tracked frames", "Trajectory", "Mesh vertices", "Mesh triangles"],
        ["RS1", "470 / 470 (100%)", "11.74 m", "335,989", "641,140"],
        ["RS2", "491 / 491 (100%)", "13.03 m", "406,031", "770,780"],
    ]
    t = Table(wrap_table(data), colWidths=[0.65 * inch, 1.35 * inch, 0.85 * inch, 1.25 * inch, 1.25 * inch], repeatRows=1)
    t.setStyle(table_style)
    story += [t, Spacer(1, 6)]
    rs1 = scaled_image(SESSIONS / "RS1" / "tsdf_topdown.png", 2.45 * inch)
    rs2 = scaled_image(SESSIONS / "RS2" / "tsdf_topdown.png", 2.45 * inch)
    real_maps = Table([
        [rs1, rs2],
        [p("(a) RS1: 335,989 vertices", caption), p("(b) RS2: 406,031 vertices", caption)],
    ], colWidths=[3.05 * inch, 3.05 * inch])
    real_maps.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
    ]))
    story += [KeepTogether([real_maps, p("Figure 1  Top-down TSDF reconstructions of the RRC ground-floor lab. Both maps use 2 cm voxels; black regions were not observed by the handheld camera.", caption)])]
    story += [p("4.3 Implemented Backend", h2)]
    story += [p(
        "The repository contains reproducible scripts for session checks, TSDF construction, relocalisation, change detection, plotting, and a complete simulation run. The real-session result confirms transfer of tracking and mapping to the D455; quantitative real-world relocalisation and change-detection tests remain to be completed.", small)]
    story.append(PageBreak())

    # Page 5
    story += [p("5 Evaluation Results", h1)]
    story += [p("5.1 Relocalisation", h2)]
    story += [p(
        "We evaluate frame 0 and twenty evenly spaced frames from each later session. Success requires at most 10 cm translation error and 5 degrees rotation error. The top-5 method runs in about 2.5 s per query on CPU. On the released sessions, depth verification raises success from 76% to 79% and, more importantly, reduces accepted wrong poses from 10% to 3%. Exhaustive matching solves all three frame-0 cold starts but takes about 57 s, showing that retrieval quality is the principal remaining bottleneck.", body)]
    data = [
        ["Method", "Queries", "Success", "Wrong pose", "Refused", "Median error"],
        ["Retrieval only", "63", "14%", "-", "-", "-"],
        ["Top-5 PnP", "63", "76%", "10%", "14%", "1.0 cm, 0.25 deg"],
        ["Top-5 PnP and depth", "63", "79%", "3%", "17%", "1.1 cm, 0.25 deg"],
        ["Cold start brute force", "3", "100%", "0%", "0%", "0.6 cm, 0.16 deg"],
    ]
    t = Table(wrap_table(data), colWidths=[1.55 * inch, 0.65 * inch, 0.72 * inch, 0.78 * inch, 0.72 * inch, 1.35 * inch], repeatRows=1)
    t.setStyle(table_style)
    story += [t, Spacer(1, 6)]
    story += [p("5.2 Change Detection", h2)]
    story += [p(
        "The unchanged S1b control produces no detections. S2 contains four changes and all four are detected. The released S3 contains four changes, of which three are detected, with no false positives under the specified centroid-and-type scoring rule. S2 therefore has precision, recall, and F1 of 1.00; S3 has precision 1.00, recall 0.75, and F1 0.86. The self-consistency filter is essential: the initial unfiltered method produced 41 false alarms on S1b and 47 on S2 because small TSDF fringes appeared as paired additions and removals.", body)]
    data = [
        ["Pair", "Detections", "Correct", "False", "Recall", "F1"],
        ["S1 vs S1b", "0", "-", "0", "-", "-"],
        ["S1 vs S2", "4", "4", "0", "1.00", "1.00"],
        ["S1 vs S3", "3", "3", "0", "0.75", "0.86"],
    ]
    t = Table(wrap_table(data), colWidths=[1.45 * inch, 0.95 * inch, 0.88 * inch, 0.72 * inch, 0.82 * inch, 0.72 * inch], repeatRows=1)
    t.setStyle(table_style)
    story += [t, Spacer(1, 7)]
    img = scaled_image(FIG / "change_S2.png", 2.6 * inch)
    figure_text = p(
        "<b>Figure 2</b>  S1 versus S2 change detections. Green points indicate added surfaces and red points indicate removed surfaces. White boxes are correct detections; dashed boxes are ground truth.",
        ParagraphStyle("SideCaption", parent=small, fontSize=9.2, leading=11.4, alignment=TA_LEFT),
    )
    ft = Table([[img, figure_text]], colWidths=[2.8 * inch, 3.2 * inch])
    ft.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 6)]))
    story += [ft]
    story.append(PageBreak())

    # Page 6
    story += [p("6 Limitations and Failure Analysis", h1)]
    story += [p(
        "The RRC ground-floor lab results establish real-world tracking and reconstruction, but they do not yet measure cross-session relocalisation accuracy or object-change precision. The simulation results still use exact reference poses and noise-free depth, so they are an upper bound on those downstream tasks. Relocalisation refusals occur in blank-wall and close-up views where few repeatable keypoints are available. Repeated chairs, plants, lamps, and beanbags can create a visually convincing but wrong PnP solution. Depth verification catches motion toward or away from a surface, but it cannot reliably detect displacement parallel to a flat wall; one S1b query remained 68 cm wrong with perfect depth consistency. Dense map-based ICP and multi-frame query evidence are the planned remedies.", body)]
    story += [p(
        "The change detector also assumes reliable alignment. Pose error can turn unchanged edges into apparent additions and removals, and the current thresholds were tuned on simulated geometry. In the released 532-frame S3, the added chair was placed on a kitchen unit and was weakly observed, with only 319 points in its ground-truth box; it is the one missed change. The S3 beanbag also lies in a cluttered corner whose axis-aligned box overlaps neighbouring surfaces. Real D455 depth has range-dependent noise and missing values, requiring a controlled pose-error transfer experiment before the same thresholds can be trusted.", body)]
    story += [p("7 Remaining Work Timeline", h1)]
    data = [
        ["Period", "Planned work", "Evidence to produce"],
        ["5 to 9 Nov", "Validate the RRC RS1 and RS2 reconstructions; complete the stability field and selective map update", "Checked real TSDF maps, updated map state, unit checks"],
        ["10 to 13 Nov", "Record at least two controlled real sessions with documented object changes and repeated starting views", "RGB-D sessions, change log, qualitative overlays"],
        ["14 to 16 Nov", "Run full simulated and real pipelines; sweep pose perturbations; compare with and without stability weighting", "Transfer curve, relocalisation and change tables, ablation"],
        ["17 to 20 Nov", "Analyse failures, profile runtime and map growth, freeze configurations", "Final figures, limitations, reproducibility log"],
        ["21 to 22 Nov", "Complete report, code cleanup, README links, and viva slides", "Submission package and presentation"],
        ["23 Nov", "Final submission", "Final PDF, code archive, viva material"],
    ]
    t = Table(wrap_table(data), colWidths=[1.02 * inch, 3.05 * inch, 2.15 * inch], repeatRows=1)
    t.setStyle(table_style)
    story += [t, Spacer(1, 7)]
    story += [p("8 Conclusion", h1)]
    story += [p(
        "The mid-semester system demonstrates the complete backend path from multi-session RGB-D data to maps, cold-start poses, and object-level changes. On the released simulation data, depth verification reduces harmful relocalisation errors and observation-aware change detection finds seven of eight changes without false alarms; the missed S3 chair exposes a data-coverage limitation. Two fully tracked D455 sessions and dense TSDF reconstructions of the RRC ground-floor lab demonstrate that the tracking and mapping backend transfers to a real site. The next milestone is to quantify real cross-session relocalisation and change detection, then use the stability field to keep the map accurate and compact across repeated visits.", body)]
    story.append(PageBreak())

    # References, excluded from the six-page main-body limit
    story += [p("References", h1)]
    reference_texts = [
        "[1] M. Labbe and F. Michaud, RTAB-Map as an open-source lidar and visual simultaneous localization and mapping library for large-scale and long-term online operation, Journal of Field Robotics, 2019.",
        "[2] D. Galvez-Lopez and J. D. Tardos, Bags of binary words for fast place recognition in image sequences, IEEE Transactions on Robotics, 2012.",
        "[3] P. Biber and T. Duckett, Dynamic maps for long-term operation of mobile service robots, Robotics Science and Systems, 2005.",
        "[4] T. Krajnik, J. P. Fentanes, J. M. Santos, and T. Duckett, FreMEn Frequency map enhancement for long-term mobile robot autonomy in changing environments, IEEE Transactions on Robotics, 2017.",
        "[5] G. Kim and A. Kim, LT-mapper A modular framework for LiDAR-based lifelong mapping, IEEE ICRA, 2022.",
        "[6] H. Gil et al., Ephemerality meets LiDAR-based lifelong mapping, IEEE ICRA, 2025.",
        "[7] B. Curless and M. Levoy, A volumetric method for building complex models from range images, ACM SIGGRAPH, 1996.",
        "[8] R. A. Newcombe et al., KinectFusion Real-time dense surface mapping and tracking, IEEE ISMAR, 2011.",
        "[9] A. Hornung, K. M. Wurm, M. Bennewitz, C. Stachniss, and W. Burgard, OctoMap An efficient probabilistic 3D mapping framework based on octrees, Autonomous Robots, 2013.",
        "[10] P.-E. Sarlin, C. Cadena, R. Siegwart, and M. Dymczyk, From coarse to fine Robust hierarchical localization at large scale, IEEE CVPR, 2019.",
        "[11] S. Izquierdo and J. Civera, Optimal transport aggregation for visual place recognition, IEEE CVPR, 2024.",
        "[12] D. DeTone, T. Malisiewicz, and A. Rabinovich, SuperPoint Self-supervised interest point detection and description, CVPR Workshops, 2018.",
        "[13] P. Lindenberger, P.-E. Sarlin, and M. Pollefeys, LightGlue Local feature matching at light speed, IEEE ICCV, 2023.",
        "[14] M. A. Fischler and R. C. Bolles, Random sample consensus A paradigm for model fitting with applications to image analysis and automated cartography, Communications of the ACM, 1981.",
        "[15] P. J. Besl and N. D. McKay, A method for registration of 3-D shapes, IEEE TPAMI, 1992.",
        "[16] H. Taira et al., InLoc Indoor visual localization with dense matching and view synthesis, IEEE CVPR, 2018.",
        "[17] M. Fehr et al., TSDF-based change detection for consistent long-term dense reconstruction and dynamic object discovery, IEEE ICRA, 2017.",
        "[18] D. Duberg, Q. Zhang, M. Jia, and P. Jensfelt, DUFOMap Efficient dynamic awareness mapping, IEEE Robotics and Automation Letters, 2024.",
        "[19] J. Qian et al., POCD Probabilistic object-level change detection and volumetric mapping in semi-static scenes, Robotics Science and Systems, 2022.",
        "[20] L. Schmid, M. Abate, Y. Chang, and L. Carlone, Khronos A unified approach for spatio-temporal metric-semantic SLAM in dynamic environments, Robotics Science and Systems, 2024.",
        "[21] N. Trekel et al., Benchmark for evaluating long-term localization in indoor environments under substantial static and dynamic scene changes, IEEE IROS, 2025.",
        "[22] M. Savva et al., Habitat A platform for embodied AI research, IEEE ICCV, 2019.",
    ]
    for ref in reference_texts:
        story.append(p(ref, refs))

    doc.build(story)
    print(OUT)


if __name__ == "__main__":
    build()
