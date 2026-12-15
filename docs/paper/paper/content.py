"""Shared manuscript content for the PDF, Word, and plain-text builders."""

TITLE = "AI-Powered Wildlife Intrusion Detection and Intelligent Smart Fencing System"
AUTHORS = "First Author, Second Author, and Third Author"
AFFIL = (
    "Department of Computer Science and Engineering, [Your Institution], [City], [Country].\n"
    "Corresponding author: First Author (e-mail: author@example.edu)."
)

ABSTRACT = (
    "An animal can be visible in a camera feed and still cross a boundary without triggering an alert. Wildlife Watch Zone "
    "runs on a local CPU. It uses a COCO-pretrained YOLOv8n model to find animals, then tracks them across sampled frames. "
    "An operator draws a fence on the camera view and can inspect the track and images behind an alert. The system accepts "
    "webcams, authorized network streams, and recordings. Optional scans expand coverage for small subjects and infrared footage. "
    "In five recordings replayed on a Mac, COCO alone matched three of five labeled exits under strict fence rules. "
    "Adding the fence-directed bear and deer detector recovered the other two. In a separate seven-clip comparison, the updated "
    "system recovered an exit missed on a compressed copy of the Andean bear recording. Matches rose from five to six out of six, "
    "with no unmatched exit alerts in either run. Mean worker CPU was 25.35% of one logical core and sampled memory peaked at "
    "439.2 MiB. The previous run used 25.72% and peaked at 459.5 MiB. In a separate 832-pixel infrared presence test, the specialist matched just "
    "three of fourteen labeled deer boxes. The results describe short development replays. Long-run performance and field "
    "error rates on the intended Windows hardware remain open."
)

INTRO = [
    "At a farm boundary, a camera can capture livestock, wildlife, and people in the same view. An animal may be visible on one side of a boundary and disappear behind cover before it reaches the other. This is a difficult case for an alert system because the operator needs to know which animal crossed and what the camera saw. Reddy et al. studied wildlife intrusion in the context of crop protection and edge computing [1]. Wildlife Watch Zone addresses the monitoring part of that problem. It draws a virtual fence on a camera view and records evidence when an animal leaves the enclosed area.",
    "We ask whether a small CPU detector can catch more exits when it follows each animal over time and makes extra checks where needed. The system treats an animal's movement out of a polygon as an exit. An animal can still be visible in the wider watch zone after the exit, so the system evaluates presence separately.",
    "The system records the track and the rule behind each alert so an operator can review the decision. We compare the default detector and its optional supplements on replayed recordings. The comparisons distinguish a matched exit from a presence alert and from a box that overlaps a manually labeled animal in one frame.",
]

RELATED = {
    "A. Camera-Trap Recognition and Site Transfer": [
        "Norouzzadeh et al. used camera-trap photographs to infer which species appeared, how many animals were visible, and what they were doing [2]. Beery et al. compared recognition at familiar and unfamiliar camera locations [3]. Their study gives a reason to reserve whole sites for field evaluation. A frame from a familiar camera may still contain a background the model has seen before.",
        "MegaDetector reports animals, people, and vehicles in camera-trap imagery [4]. Its generic animal boxes can give the tracker a position in an infrared frame where the main detector struggles. Wildlife Watch Zone stores those boxes as animal detections and leaves the species unidentified.",
    ],
    "B. CPU Detection and Boundary Events": [
        "The primary detector uses MS COCO weights [5] for YOLOv8n [6] and runs on the CPU through ONNX Runtime [7]. The default categories cover people and several kinds of livestock and wildlife. Deer require additional weights and a suitable class map.",
        "Our replay score asks whether an alert follows the labeled crossing of the same animal. Studies of edge detection and camera-site transfer provide context for the choice of a small detector and the field test design [1], [3]. The evaluated software and scripts are available at the revision listed in [8].",
    ],
}

METHOD_INTRO = (
    "Fig. 1 follows a frame from the camera or recording to the dashboard. The host decodes the stream and keeps the latest "
    "frame for inference. The watch zone and virtual fence use the same detections and save their evidence in the session "
    "output. The dashboard also supports offline review of photos and recordings."
)
METHOD = {
    "A. Camera Input, Sampling, and Operator Interface": [
        "OpenCV captures frames from a local webcam or file. Its FFmpeg backend supports decoding authorized RTSP streams. A busy worker can skip stale frames and analyze the newest eligible one. Replays run at the speed of the original recording. Headless replay alternates between two reusable decode buffers and copies the chosen frame for analysis. At a 416-pixel detector setting, the Low power and Balanced profiles target three and five analyzed frames per second, respectively [8].",
        "FastAPI and Uvicorn serve a dashboard built with React, TypeScript, and Vite. The operator loads an image from the camera and places vertices along the boundary. An optional image-edge guide helps with placement. The fence is a polygon and the separate watch zone is a rectangle. In the dashboard the operator can choose which groups to track, review numbered boxes, and open the evidence. Offline analysis saves annotated media and decision traces [8].",
    ],
    "B. Primary Detection and Optional Spatial or Night Checks": [
        "Before running the model, the CPU path resizes the frame without changing its aspect ratio, pads it to the model stride, and normalizes pixel values. It returns boxes in the coordinates of the source frame. The default map includes people, cows, sheep, horses, elephants, bears, zebras, and giraffes. The detector score floor is 0.45, and overlap suppression uses an IoU threshold of 0.45. The default score required for a decision is 0.60. A detection outside the class map is labeled unknown [8].",
        "An operator can mark an area for a closer look. The system can scan a crop or overlapping tiles, using source pixels before the preview is scaled. The scheduler caps extra passes. Cropping gives a distant subject more space in the detector input, with results limited by the detail captured by the camera [8].",
        "Night review displays possible animal detections for inspection. The fence supplement can pass qualifying boxes to the tracker. The expanded bear and deer detector uses a 640-pixel input. It checks every other analyzed frame when idle and can check successive frames if a credible subject appears near the fence. Overlap checks screen out conflicts with a sufficiently confident COCO livestock box or another conflicting detection. For small, nearly monochrome frames, an optional Compact MegaDetector pass uses bilateral filtering and a 352-pixel input. Each feed uses one auxiliary detector at a time. In the compressed bear replay, the auxiliary box carried the generic animal label and the reference annotation supplied the species [4], [8].",
    ],
    "C. Boundary Geometry, Tracking, and Alert Rules": [
        "The operator places the fence in normalized image coordinates. For an animal, the tracker uses the bottom center of its box as the anchor. A close-up person profile can use the box center. The anchor's signed distance to the polygon is positive inside and negative outside. The default edge band extends 0.015 times the shorter image dimension on either side of the line. Observations within this band contribute no crossing vote [8].",
        "When a new detection arrives, the tracker looks for candidates in the same mapped group and within a feasible distance. A one-to-one assignment uses predicted anchor movement, box overlap, and a penalty when raw labels differ. A track can retain its ID through a short gap, but missing samples reset the consecutive counts. A detection below threshold or inside the edge band cannot count as an outside observation. Old tracks expire. A degraded view or a capture reset clears the tracking state [8].",
        "Under the strict rule, two consecutive qualifying inside samples arm a track. An alert follows two consecutive qualifying outside samples for that track, after which the system clears the armed state. An optional adaptive rule checks confidence and movement for visible tracks near the fence. The replay comparisons use strict arming. People can also trigger entry or exit alerts with the configured anchor. For animal presence, the same group must qualify in the current sample and in at least two of the preceding four. A person who meets the watch-zone conditions can change the status immediately [8].",
    ],
    "D. Evidence, Local Operation, and Diagnostics": [
        "A live alert records its ID, source time, observed positions, detection scores, and the rule that fired. The worker stores available entry and exit JPEGs, writes a CSV of alerts, and records decisions in JSON Lines. The dashboard displays the reason beside the images. Browser notices require permission, and optional server delivery uses a separate queue. Local camera profiles can store source references. In headless mode, separate workers record timing and resource use for each feed [8].",
    ],
}
ALGORITHM = [
    ("Algorithm 1. Strict fence exit for an observed track", [
        "1. Associate the detection with a current track.",
        "2. Check its confidence and distance to the edge.",
        "3. Arm after two qualifying inside observations.",
        "4. Alert after two qualifying outside observations",
        "   for the same armed track.",
        "5. Save the evidence and clear the armed state.",
    ]),
]

DATASET = [
    "The primary detector uses the original COCO weights [5], [6]. The first bear and deer experiment fine-tuned those weights on ENA24 boxes, with 406 training images and 129 validation images [9]. Training used AdamW for 14 epochs at 416 pixels with batches of 12. The first eight layers stayed frozen. A further eight epochs incorporated Andean bear images from the Wildlife Conservation Society and deer images from Open Images. The expanded split contains 601 training and 147 validation images [10], [11], [12]. The crossing recordings were used for development replays. Since the original ENA24 split lacked site identifiers, it used separate ranges of image IDs.",
    "The 832-pixel presence experiment used a second checkpoint. Fine-tuning lasted five epochs at 512 pixels and added 140 cattle frames with empty labels and 63 infrared frames from MammAlps training cameras. The test lasted 203.8 s, including 190.8 s from 21 cattle-only recordings. It also included an infrared red deer recording with fourteen labeled boxes and an infrared bear recording used for presence scoring [13], [14], [15].",
    "The five crossing recordings contain five labeled exits in 132.96 s. A 480 x 270 compressed copy of the Peru clip tests the same crossing with poorer image quality. A separate cattle clip has no labeled exit. Counting the repeated crossing, Table I lists seven clips and six exit instances over 161.20 s [16], [17], [18], [19], [20]. Fig. 2 gives the duration of each clip. Fig. 3 shows the evaluation conditions, including a distant roe deer, overlapping zebras, and the infrared badger and cattle controls. Fig. 4 illustrates the edge band.",
]

SETUP = [
    "The recordings ran at normal speed. The replay host was an Apple M4 Pro equipped with 24 GiB of RAM. ONNX Runtime ran the 416-pixel COCO detector on the CPU, with the Low power profile targeting three analyzed frames per second. The scorer checks file hashes and frame counts. The manifests list the input preparation, fence coordinates, labeled tracks and exits, and verified empty intervals [16], [17]. The seven-clip variants use the same COCO checkpoint and strict rule. The updated run changes the infrared path, auxiliary warm-up, and frame buffering together [20].",
    "For each analyzed sample, the scorer interpolates reference boxes between visible keyframes when the gap allows it. It links detections to reference animals with a greedy one-to-one match at a minimum intersection over union (IoU) of 0.50. The scorer counts an identity switch when a reference animal receives a different track ID after an earlier match. To count as a matched exit, an alert must come from that animal's assigned track within three seconds after its first labeled outside frame. Each labeled exit can be matched once [8], [19].",
    "An unmatched alert can come from a duplicate, the wrong track, or an alarm outside the matching window. An exit is missed if it receives no matching alert. We subtract the reference exit timestamp from the alert timestamp in the recording. We weight each clip's CPU measurement by playback duration and report the result relative to one logical core. For memory, we take the maximum observed resident set size (RSS) among all replay workers. The measurements cover the replay worker. Browser load and CCTV network transport are outside that scope [19], [20].",
]

RESULTS = [
    "On the five-recording replay, COCO alone matched both zebra exits and the Oregon black bear exit. It missed the distant roe deer and the infrared Andean bear. With the fence supplement, the tracker matched all five exits and switched IDs once, down from three switches in the baseline. Median source-time delay was 0.16 s for the three baseline matches and 0.40 s for the five supplemented matches. Mean CPU rose from 22.18% to 26.71% of one core, and peak sampled RSS rose from 334.4 to 459.5 MiB (Table II) [19].",
    "Both seven-clip runs caught the five original exits. Only the updated run caught the exit on the compressed copy, raising the count from five of six to six of six. Each run had one identity switch, no unmatched exit alerts, and no discards after frame selection. All eight labeled observations of the compressed clip matched. The scorer placed the exit at 3.80 s and the alert arrived at 4.68 s, a difference of 0.88 s in the recording. The auxiliary detector reported an animal without a species label. The cattle-only replay produced neither a wildlife presence alert nor an exit alert in either run [20].",
    "Across the seven clips, worker CPU averaged 25.35% of a core in the updated run and 25.72% previously. The corresponding memory peaks were 439.2 and 459.5 MiB. For the compressed clip alone, peak RSS fell from 403.7 to 321.3 MiB and CPU use fell from 17.32% to 16.76% (Fig. 5). The cattle clip used more CPU, rising from 30.39% to 32.59%, while peak RSS fell from 406.2 to 382.0 MiB. Both runs decoded 4,030 frames. The previous version analyzed 487 samples and the updated version analyzed 486 [20].",
    "The 832-pixel presence test raised alerts on the red deer and bear clips, but it matched only 3 of 14 labeled deer boxes in its adaptive setting. It used 22.26% of one core and peaked at 250.3 MiB of RSS. COCO alone used 13.75% and 183.7 MiB on the same recordings. The adaptive setting raised no false wildlife alerts across 21 cattle clips. With the alternate deer threshold of 0.10, box matches increased to 6 of 14 and false wildlife alerts occurred in two cattle clips [15]. In a separate test, a marked crop recovered 24 of 39 cattle boxes across three frames. The full-frame pass recovered 17 of 39. Table III keeps these frame-level and presence results separate from exit scoring [21].",
]

DISCUSSION = [
    "The missing deer label in COCO matters at the fence. In the original replays, the added bear and deer boxes gave the tracker enough evidence to confirm the missed exits. In the compressed recording, the generic detector supplied an observation beyond the fence. Fig. 6 shows when the system gathered the entry evidence, when the reference animal crossed, and when the alert was recorded [19], [20].",
    "CPU rose when we added the expanded supplement to the five-recording run. The later seven-clip comparison changed an existing supplemental configuration, and the average dropped slightly. That update bundled filtering, model selection, warm-up, and buffer reuse, so the replay cannot show how much any one change contributed. The supplemental detections feed the fence tracker while the COCO presence vote uses its own detections.",
    "For an operator reviewing a missed or unexpected alert, the record shows where to start. A box might never have appeared, its ID might have changed, or the track might have ended before the software observed enough outside positions. The saved images and rule log help identify which case applies.",
]

LIMITATIONS = [
    "These are short development replays drawn from clips used during tuning. The compressed copy repeats a crossing already represented in the suite. Zero unmatched alerts in 161.20 s leave the field false-alert rate uncertain, especially for hours of empty footage or crowded livestock scenes.",
    "Sparse annotations leave some intervals unscored. Frame skipping, overlapping animals, and occlusion can break a track. The anchor and fence are drawn in the image plane. On sloped ground, or when the camera moves or an animal's feet disappear, the anchor can shift relative to the physical boundary. The system may miss an exit if the track loses the visible observations needed to confirm it.",
    "The resource figures apply to replay on the Mac. A previous 15-minute Mac soak used another setup and a different pair of recordings [22]. The updated build still needs sustained testing on the older Windows PC, including CCTV connectivity, simultaneous feeds, and alert delay. Species coverage is limited by the default class map and the generic label used by the infrared detector.",
]

FUTURE = [
    "The next evaluation should reserve entire camera sites before tuning. Full day and infrared sessions should include empty periods, livestock, distant wildlife, and animals that overlap or cross together. For each animal, the reviewer assigns a persistent ID, marks its visible boxes, and records the first exit. Those records support comparisons of missed exits, false alerts per camera-hour, ID switches, and delay.",
    "Run the same fixed configuration on the intended Windows PC with authorized CCTV. Record the hardware, stream codec, sampled frames and discards, latency, CPU use, and peak RSS. Change one part of the optional detection or buffering path at a time and repeat the run. The labeled field records can then guide a comparison with a compact wildlife detector or a second tracker.",
]

CONCLUSION = [
    "Wildlife Watch Zone applies a virtual fence to a camera view and records the observations behind each alert. COCO alone matched three of five exits in the strict replay. The optional fence detector matched all five. The later seven-clip run recovered the exit in compressed infrared footage and lowered peak sampled worker memory. The separate presence test still found few labeled deer boxes, showing why a presence alert tells only part of the story. Longer runs at new sites and on the target Windows PC are needed to measure field performance.",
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
