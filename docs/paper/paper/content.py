"""Shared manuscript content for the PDF, Word, and plain-text builders."""

TITLE = "AI-Powered Wildlife Intrusion Detection and Intelligent Smart Fencing System"
AUTHORS = ""
AFFIL = ""

ABSTRACT = (
    "Reliable virtual-fence alerts require the system to recognize an animal, maintain its identity across sampled frames, "
    "and observe its movement across a camera boundary. This paper presents Wildlife Watch Zone, a local CPU monitoring system "
    "that combines a COCO-pretrained YOLOv8n detector with motion-based track association and image-plane fence rules. "
    "It accepts webcams, authorized network cameras, and recordings. An operator can draw a fence and review the track, "
    "rule, and entry and exit images that support each alert. Optional spatial scans and night detectors address small or "
    "low-visibility subjects. On a five-recording Mac replay, strict COCO-only monitoring matched three of five labeled exits. "
    "A fence-directed bear/deer supplement matched all five. A seven-clip regression that included a compressed copy of the "
    "Peru bear recording and a cattle control improved from five to six matched exits out of six, with zero unmatched exit alerts "
    "in either run. The updated worker averaged 25.35% of one logical core and peaked at 439.2 MiB RSS, compared with "
    "25.72% and 459.5 MiB in the previous run. In a separate 832-pixel infrared presence pilot, the specialist matched three of "
    "fourteen labeled deer boxes. These short replays establish functional behavior under the tested conditions. Sustained "
    "performance and field error rates on the intended Windows hardware remain unmeasured."
)
INDEX_TERMS = (
    "Camera traps, edge computing, infrared imaging, object detection, object tracking, virtual fences, wildlife monitoring."
)

INTRO = [
    "Visual monitoring at farm boundaries depends on more than detecting an animal in a single image. A camera may see livestock, wildlife, and people in the same scene. A small or partly hidden animal can disappear from detections before it crosses the boundary. A practical alert must identify the track and show which observed positions supported the decision. Reddy et al. placed animal-intrusion monitoring in an edge computing and crop-protection context [1]. Wildlife Watch Zone addresses the software monitoring task with a camera host and a virtual boundary. It issues software alerts and stores evidence for operator review. The fence is a polygon in the camera view.",
    "The research question is whether a compact CPU detector, a short temporal history, and optional detail checks can improve observed crossing coverage within a measurable resource budget. An exit in this study is movement from inside a marked polygon to outside it. A watch-zone alert reports whether a group is currently visible in a selected area. The distinction matters when, for example, an animal remains in an image after crossing the polygon.",
    "The work contributes a local monitoring pipeline with inspectable track and alert records, a bounded supplementary detection policy that preserves the default detector, and an identity-aware replay protocol. The results compare three distinct endpoints: complete crossing events, sparse matches to labeled animal boxes, and wildlife presence alerts. These endpoints support different conclusions and are reported separately.",
]

RELATED = {
    "A. Camera-Trap Recognition and Site Transfer": [
        "Norouzzadeh et al. showed that deep networks can identify, count, and describe animals in camera-trap imagery [2]. Beery et al. used fixed camera locations to study how recognition changes when a model encounters an unfamiliar environment [3]. Those results motivate separating sites during field evaluation. A held-out frame from a familiar camera and a full recording from a new camera pose different tests.",
        "Microsoft's MegaDetector provides generic animal, person, and vehicle detections for camera-trap imagery [4]. A generic animal box can support review or tracking when a species model struggles with infrared footage. Its animal category is generic. Wildlife Watch Zone preserves that distinction when recording detections from the compact infrared supplement.",
    ],
    "B. CPU Detection and Boundary Events": [
        "MS COCO supplies broad object categories, including people and several livestock and wildlife labels [5]. Wildlife Watch Zone uses the COCO-pretrained YOLOv8n detector [6] with CPU ONNX Runtime for the reported replays [7]. COCO provides useful default coverage, while deer and several locally important species require suitable additional weights and class maps.",
        "Prior work motivates on-device detection and camera-site transfer [1], [3]. The present evaluation focuses on a different unit of analysis: an exit associated with the correct animal and observed after its labeled crossing time. The software and benchmark scripts are pinned to the merged project revision in [8].",
    ],
}

METHOD_INTRO = (
    "Fig. 1 shows the live computation and the separate offline media path. A local host decodes frames, runs detection and "
    "tracking, and serves an operator dashboard. A camera frame passes through the newest-frame buffer before inference. "
    "Two decision paths share detections and write their evidence to the same session output."
)
METHOD = {
    "A. Camera Input, Sampling, and Operator Interface": [
        "OpenCV reads a host webcam or local file, and its FFmpeg backend supports authorized RTSP streams and decoding. The live worker analyzes the newest eligible frame, so a busy worker can skip intermediate frames without building a backlog. Normal-speed file replay exercises the live rules. In headless replay, two decode buffers are reused and the selected frame gets a separate copy. The Low power and Balanced profiles target three and five analyzed frames per second, respectively. Both use a 416-pixel live detector setting [8].",
        "FastAPI and Uvicorn serve the React, TypeScript, and Vite interface. The operator can load a reference frame, draw the fence, select tracked groups, inspect numbered boxes, and open the alert evidence. The photo and recording review paths provide annotated media and decision traces. The live watch zone is a rectangle, and the independent virtual fence is a polygon. The interface can use an image-edge guide while the operator places the fence vertices [8].",
    ],
    "B. Primary Detection and Optional Spatial or Night Checks": [
        "The primary CPU ONNX path resizes the image while preserving aspect ratio, pads to the model stride, normalizes the pixel values, and maps selected boxes back to source coordinates. The default mapping includes person, cow, sheep, horse, elephant, bear, zebra, and giraffe. The detector uses a 0.45 score threshold and a 0.45 nonmaximum-suppression IoU threshold in the supplied configuration. The standard decision score threshold is 0.60. Unmapped detections remain available as unknown objects [8].",
        "A selected detail area can receive a time-budgeted crop or overlapping tile scan. The decoder retains source image detail for inference, while display scaling applies to rendered previews. The live crop scheduler limits additional passes. A marked area enlarges a distant subject in the model input. Its effectiveness depends on the detail available in the camera image [8].",
        "Two optional night paths serve different purposes. Generic night review can show possible animal boxes for inspection. The fence supplement adds qualifying boxes to tracking only. The expanded bear/deer policy uses a 640-pixel detector setting. It probes every other analyzed frame while idle and runs consecutive checks when a credible subject appears near the fence. Overlap checks reject conflicts with sufficiently confident COCO livestock or other conflicting detections. For a small near-monochrome source, an optionally configured Compact MegaDetector export uses a bilateral filter and a 352-pixel inference setting. The feed uses one auxiliary detector at a time. The compact model reports a generic animal, while the hand label supplies the bear identity in the compressed replay [4], [8].",
    ],
    "C. Boundary Geometry, Tracking, and Alert Rules": [
        "The operator defines the polygon in normalized image coordinates. The animal anchor is the bottom center of its box. The close-up person mode can use the box center. The tracker computes the signed distance from the anchor to the polygon: positive inside, near zero at the edge, and negative outside. A margin equal to 0.015 times the shorter image dimension forms the default edge band [8].",
        "The tracker gates possible associations by mapped group and feasible displacement. A one-to-one assignment minimizes a cost based on predicted anchor displacement, overlap with the current or motion-projected box, and a raw-label mismatch penalty. A track can carry its ID across a short missing interval. A disappearance, low-confidence sample, or observation in the edge band supplies no qualifying outside point. Missing samples reset consecutive counters. Old tracks expire, and a degraded view or capture reset clears current tracking state [8].",
        "For a strict animal exit, two consecutive qualifying inside observations arm a track. Two consecutive qualifying outside observations of that armed track confirm its exit and clear the armed state. The implementation can also report person entry or exit using the selected person anchor. The optional adaptive rule handles specific visible near-edge trajectories with additional confidence and movement checks. The benchmark comparisons use strict arming. Animal presence uses at least three qualifying samples among the last five and requires the group to appear in the current sample. A qualifying person in the watch zone can change the status immediately [8].",
    ],
    "D. Evidence, Local Operation, and Diagnostics": [
        "The live worker records alert identifiers, source times, observed positions, scores, and rules. It saves entry and exit JPEGs where available, an alert CSV, and a JSON Lines decision trace. The dashboard presents the decisions in plain language alongside the images. Optional browser desktop notifications depend on browser permission. Optional server alerts use a separate delivery queue. Local camera profiles can store source references, and headless workers run separate feeds with per-process timing and resource logs [8].",
    ],
}
ALGORITHM = [
    ("Algorithm 1. Strict fence exit for an observed track", [
        "1. Associate the detection with a current track.",
        "2. Test its confidence and polygon distance.",
        "3. Two qualifying inside samples arm the track.",
        "4. Two qualifying outside samples emit the exit",
        "   if the same track is armed.",
        "5. Save the supporting evidence and clear arming.",
    ]),
]

DATASET = [
    "The default model uses the existing COCO weights [5], [6]. An exploratory bear/deer pilot started from those weights and used ENA24 bounding boxes [9]. Its first split held 406 training images and 129 validation images. The pilot ran for 14 epochs at 416 pixels with AdamW and a batch size of 12, freezing the first eight layers. A subsequent eight-epoch expansion added Wildlife Conservation Society Andean bear examples and Open Images deer images. The expanded release reports 601 training and 147 validation images [10], [11], [12]. The training manifests use still images from the listed datasets, and the crossing clips serve as development replays. The original ENA24 split used separated image-ID ranges because site identifiers were unavailable.",
    "The 832-pixel presence pilot used a separate checkpoint. It was fine-tuned for five epochs at 512 pixels with 140 empty-label cattle background frames and 63 infrared frames from MammAlps training cameras. Its small reproduction set contains one infrared red deer sequence with fourteen sampled reference boxes, one infrared bear presence sequence with no dense box labels, and 21 cattle-only clips spanning 190.8 s. The full presence test spans 203.8 s [13], [14], [15].",
    "Table I lists the original five crossing recordings and two additional controls. The five recordings total 132.96 s and supply five labeled exits. The added 480 x 270 compressed copy of the Peru recording repeats an existing event under different image quality. The cattle control contains no labeled exit. The full replay suite contains seven clips over 161.20 s and six exit instances, including the repeated event [16], [17], [18], [19], [20]. Fig. 2 shows the exposure by clip. Fig. 3 illustrates the range of visual conditions with resized full frames from four evaluation recordings. The dark badger sequence and livestock recording serve as no-exit controls. The zebra and roe deer frames illustrate overlapping subjects and a distant target. Fig. 4 shows how the fence rule treats an observation near the edge.",
]

SETUP = [
    "An Apple M4 Pro host (24 GiB RAM) replayed the recordings at their original speed. The Low power profile targeted three analyzed samples per second with the COCO detector at 416 pixels in CPU ONNX Runtime. The evaluator checks prepared input hashes and frame counts. Codec preparation, boundary vertices, labeled exit timestamps, labeled tracks, and visible empty intervals are recorded in the two manifests [16], [17]. Both seven-clip variants use strict crossing rules and the same COCO checkpoint. The updated configuration changes the optional infrared path, auxiliary warm-up, and headless replay buffering together [20].",
    "At each analyzed sample the scorer interpolates reference boxes between visible keyframes when the label gap permits it. A greedy one-to-one assignment links reference boxes to predicted track IDs at IoU of at least 0.50. A new assigned ID for a previously matched reference animal counts as an identity switch. An exit alert matches one unused ground-truth exit if it belongs to the same assigned reference animal at the alert sample and occurs within three seconds after the first labeled outside frame [8], [19].",
    "A missed exit lacks a matched alert. An unmatched alert includes a duplicate, an incorrect track, or an alert outside the scoring interval. Delay is the difference between alert source time and first labeled outside time. Mean worker CPU is weighted by replay wall time and expressed as a percentage of one logical core. The reported RAM is peak sampled resident set size (RSS) among individual workers. The CPU and memory values cover the worker and exclude the browser and a physical CCTV network [19], [20].",
]

RESULTS = [
    "Table II separates the five-recording strict rerun from the seven-clip regression. On the five recordings the COCO-only baseline matched two zebra exits and the Oregon black bear exit. Neither the distant roe deer crossing nor the Andean bear crossing in infrared produced a matched alert. With the expanded fence supplement, all five matched and identity switches fell from three to one. Median source-time alert delay was 0.16 s for the three baseline matches and 0.40 s for the five supplemented matches. Mean CPU rose from 22.18% to 26.71% of a core. The sample peak RSS increased from 334.4 MiB to 459.5 MiB [19].",
    "The seven-clip comparison checks performance on the original recordings, the compressed copy, and the cattle control. The previous supplement matched five of six exits and the updated build matched six of six. The five original events matched in both runs. There were zero unmatched exits in both runs, one identity switch per run, and no selected-frame discards. For the compressed clip, the scorer matched all eight labeled observations. The hand-labeled exit was at 3.80 s and the alert at 4.68 s, giving a delay of 0.88 s. The optional model's output remained a generic animal label. Neither configuration generated a wildlife presence alert or a fence exit alert during the cattle-only replay [20].",
    "Weighted CPU across the seven clips changed from 25.72% to 25.35% of one core. The highest worker RSS sample was 459.5 MiB for the previous run and 439.2 MiB for the updated run. The compressed clip's peak fell from 403.7 to 321.3 MiB, and its CPU changed from 17.32% to 16.76%. The cattle control's CPU increased from 30.39% to 32.59% while its peak RSS fell from 406.2 to 382.0 MiB. Both variants decoded 4,030 source frames and analyzed 487 and 486 samples, respectively. Fig. 5 plots sampled worker RSS for the suite and for the compressed clip [20].",
    "Table III reports the separate presence and box-matching experiments. The 832-pixel specialist matched 3 of 14 red deer reference boxes in its adaptive configuration and raised deer and bear presence alerts. It used 22.26% of one core and 250.3 MiB, compared with 13.75% and 183.7 MiB for COCO alone on the same presence clips. It raised zero false wildlife presence alerts on the 21 cattle clips. The alternate 0.10 deer threshold matched 6 of 14 boxes and raised false wildlife presence alerts in two cattle clips [15]. A different cattle study matched 24 of 39 labeled boxes across three frames using a marked detail crop, compared with 17 of 39 for the full-frame detector [21]. Those sparse matched-box counts measure localization on the labeled frames.",
]

DISCUSSION = [
    "The default model's missing deer label limits direct species coverage. The five-recording miss review pointed to detector or track evidence near the boundary. The fence supplement supplied additional boxes for the deer and the bear in the tested sequences. On the compressed bear copy, the generic detector gave the tracker an observed box across the fence. Fig. 6 shows the times used to interpret the recovered alert [19], [20].",
    "The higher cost of the expanded supplement in the five-recording experiment differs from the small decrease in average CPU in the later seven-clip version comparison. Those experiments use different comparators. The updated build changes several implementation details together. The stored results therefore show the combined system change and cannot assign an independent effect to filtering, model selection, warm-up, or buffer reuse. Keeping the supplemental outputs out of the presence vote also separates their effect on tracking from the normal COCO presence status.",
    "The system exposes the detector result, track association, and fence rule for alert review. These traceable decision stages help distinguish a missing box, a lost identity, and an unconfirmed crossing. The explanation concerns the camera observations and software rule that produced the alert. It describes the system's observed evidence for each alert.",
]

LIMITATIONS = [
    "The five-recording and seven-clip sets are short development regressions. The compressed clip repeats one of the original exits. The observations are dependent and the clips were reused during tuning. Zero unmatched alerts over 161.20 s provide little information about the field false-alert rate, especially during long empty periods or difficult livestock-only footage.",
    "Sparse labels can leave intervals unscorable. Overlap, frame drops, pose changes, and occlusion can cause missing boxes or identity switches. The bottom-center anchor and the drawn polygon operate in image coordinates. Camera motion, perspective, sloping ground, and a hidden foot can move the apparent anchor relative to the physical boundary. A track that loses visible evidence before crossing can still yield a missed exit.",
    "The reported resource figures were measured on the Mac replay host. A previous 15-minute Mac soak loop measured load with a different configuration and footage pair. The current build still requires its own endurance test. Sustained runs on the older Windows PC, deployment CCTV interoperability, multi-camera capacity, and field alert delay remain unverified [22]. The detector map and generic infrared label also limit the species claims that can be made from an alert.",
]

FUTURE = [
    "Use separate sites for development and evaluation. Record complete daylight and infrared sessions that include long empty periods, livestock-only intervals, occlusion, paired crossings, and distant subjects. Label visible boxes, persistent track IDs, and the first clear exit time. A fixed protocol can then compare missed exits, false alerts per camera-hour, identity switches, and delay without using the test footage to choose thresholds.",
    "Run the pinned configuration on the intended Windows PC with authorized field CCTV. Record hardware, codec, input rate, selected-frame discards, latency, CPU, and peak RSS over extended sessions. Compare the optional detector and buffer changes one at a time and repeat runs to estimate measurement variation. Evaluate a compact wildlife model and a tracking comparator if the new field data identify a clear source of misses.",
]

CONCLUSION = [
    "Wildlife Watch Zone combines local CPU detection with per-track virtual-fence decisions and reviewable evidence. In the strict five-recording replay COCO alone matched three of five exits, while the optional fence supplement matched five. The updated seven-clip regression recovered the compressed bear exit and reduced sampled peak worker RAM relative to the previous supplemented build. The separate infrared pilot showed that detecting the presence of a deer can coexist with weak frame-by-frame box coverage. These results support a reproducible pilot and motivate independent, longer validation on the intended device.",
]

BASE = "https://github.com/koushikpranank/wildlife-watch-zone/blob/4a691e37ccad94569d7eb9cec94cee9ce302955e/"
# Each online locator is shown in a compact form in PDF and DOCX and in full in source text.
REFERENCES = [
('K. V. Reddy et al., "Edge AI in Sustainable Farming: Deep Learning-Driven IoT Framework to Safeguard Crops From Wildlife Threats," IEEE Access, vol. 12, pp. 77707-77723, 2024.', "https://doi.org/10.1109/ACCESS.2024.3406585", "doi: 10.1109/ACCESS.2024.3406585"),
    ('M. S. Norouzzadeh et al., "Automatically identifying, counting, and describing wild animals in camera-trap images with deep learning," Proc. Natl. Acad. Sci. USA, vol. 115, no. 25, pp. E5716-E5725, 2018.', "https://doi.org/10.1073/pnas.1719367115", "doi: 10.1073/pnas.1719367115"),
    ('S. Beery, G. Van Horn, and P. Perona, "Recognition in Terra Incognita," in Proc. ECCV, 2018, pp. 456-473.', "https://openaccess.thecvf.com/content_ECCV_2018/papers/Beery_Recognition_in_Terra_ECCV_2018_paper.pdf", "CVF Open Access"),
    ('Microsoft AI for Good Lab, "PyTorch-Wildlife model weights," MegaDetector V6 Compact checkpoint, Zenodo.', "https://doi.org/10.5281/zenodo.15398270", "doi: 10.5281/zenodo.15398270"),
    ('T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," in Proc. ECCV, 2014, pp. 740-755.', "https://doi.org/10.1007/978-3-319-10602-1_48", "doi: 10.1007/978-3-319-10602-1_48"),
    ('Ultralytics, "YOLOv8 model documentation." [Online]. Available:', "https://docs.ultralytics.com/models/yolov8/", "docs.ultralytics.com/models/yolov8"),
    ('Microsoft, "Get started with ONNX Runtime in Python." [Online]. Available:', "https://onnxruntime.ai/docs/get-started/with-python", "ONNX Runtime documentation"),
    ('Wildlife Watch Zone, source code and evaluator, revision 4a691e37, Dec. 2026. [Online]. Available:', "https://github.com/koushikpranank/wildlife-watch-zone/tree/4a691e37ccad94569d7eb9cec94cee9ce302955e", "GitHub source revision"),
    ('LILA BC, "ENA24-detection," Eastern North America camera-trap bounding-box annotations. [Online]. Available:', "https://lila.science/datasets/ena24detection", "LILA BC ENA24-detection"),
    ('Wildlife Conservation Society and LILA BC, "WCS Camera Traps." [Online]. Available:', "https://lila.science/datasets/wcscameratraps", "LILA BC WCS Camera Traps"),
    ('Google, "Open Images V7," object bounding-box annotations. [Online]. Available:', "https://storage.googleapis.com/openimages/web/download_v7.html", "Open Images V7"),
    ('Wildlife Watch Zone, "Night and distant-animal model pilot." [Online]. Available:', BASE + "docs/NIGHT_MODEL_PILOT.md", "Night model pilot"),
    ('EPFL ECEO and Mathis Group, "Prompting-MammAlps," dataset and metadata. [Online]. Available:', "https://huggingface.co/datasets/amathislab/Prompting-MammAlps", "MammAlps dataset card"),
    ('H. Liu, "CattleBehaviours6," ver. 1, Zenodo, 2026.', "https://doi.org/10.5281/zenodo.23064957", "doi: 10.5281/zenodo.23064957"),
    ('Wildlife Watch Zone, "Fresh night and cattle validation." [Online]. Available:', BASE + "docs/FRESH_NIGHT_CATTLE_VALIDATION.md", "832-pixel presence pilot"),
    ('Wildlife Watch Zone, "Crossing study reference manifest," original five recordings and labels. [Online]. Available:', BASE + "docs/examples/crossing-study/references.json", "Five-recording manifest"),
    ('Wildlife Watch Zone, "Crossing study control manifest," compressed Peru and cattle controls. [Online]. Available:', BASE + "docs/examples/crossing-study/controls.json", "Control manifest"),
    ('H. Plenge et al., "Camera trap evidence of the cathemeral behavior of Andean bears," Zenodo, 2026.', "https://doi.org/10.5281/zenodo.19964656", "doi: 10.5281/zenodo.19964656"),
    ('Wildlife Watch Zone, "Full-recording crossing benchmark." [Online]. Available:', BASE + "docs/CROSSING_STUDY.md", "Crossing study"),
    ('Wildlife Watch Zone, "Compressed infrared and cattle replay." [Online]. Available:', BASE + "docs/COMPRESSED_IR_REPLAY.md", "Seven-clip comparison"),
    ('Wildlife Watch Zone, "Marked detail detection benchmark." [Online]. Available:', BASE + "docs/MARKED_DETAIL_REPORT.md", "Marked detail report"),
    ('Wildlife Watch Zone, "Model switch gate: Interim validation." [Online]. Available:', BASE + "docs/MODEL_SWITCH_GATE.md", "Interim soak and validation"),
]
