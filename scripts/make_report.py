"""Builds the PDF report from outputs/report/stats_<run>.json (run report_stats.py first).

  python scripts/make_report.py --run v5_drift --test-log outputs/test1_skeleton_v5.json --test-video outputs/test1_skeleton_v5.mp4
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csipose.sessions import ACTIVITIES, OUT

REPORT = OUT / "report"
STATS = {}  # filled in main() from stats_<run>.json
ACT = ACTIVITIES
ACT_KO = {"stand": "서있기", "walk": "걷기", "fall": "넘어지기", "lie": "누워있기", "slow_lie": "천천히 눕기", "other": "기타"}
JOINTS = ["코", "왼어깨", "오른어깨", "왼팔꿈치", "오른팔꿈치", "왼손목", "오른손목", "왼골반", "오른골반", "왼무릎", "오른무릎", "왼발목", "오른발목"]

# reference palette (light): one series hue, a neutral reference, text inks
BLUE, GRAY, INK, INK2, GRID = "#2a78d6", "#a8a7a1", "#0b0b0b", "#52514e", "#e4e3df"
SEQ = ["#f4f8fd", "#d7e6f8", "#a9cbf1", "#6fa7e6", "#2a78d6", "#1d5aa6", "#123c72"]

pdfmetrics.registerFont(TTFont("Malgun", r"C:\Windows\Fonts\malgun.ttf"))
pdfmetrics.registerFont(TTFont("MalgunBd", r"C:\Windows\Fonts\malgunbd.ttf"))
pdfmetrics.registerFontFamily("Malgun", normal="Malgun", bold="MalgunBd", italic="Malgun", boldItalic="MalgunBd")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

S = {
    "title": ParagraphStyle("title", fontName="MalgunBd", fontSize=20, leading=28, textColor=INK, spaceAfter=6),
    "sub": ParagraphStyle("sub", fontName="Malgun", fontSize=10, leading=15, textColor=INK2, spaceAfter=14),
    "h1": ParagraphStyle("h1", fontName="MalgunBd", fontSize=14, leading=20, textColor=INK, spaceBefore=10, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="MalgunBd", fontSize=11, leading=16, textColor=INK, spaceBefore=8, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="Malgun", fontSize=9.2, leading=14.5, textColor=INK, spaceAfter=5),
    "small": ParagraphStyle("small", fontName="Malgun", fontSize=8, leading=11.5, textColor=INK2),
    "cell": ParagraphStyle("cell", fontName="Malgun", fontSize=8.2, leading=11, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="MalgunBd", fontSize=8.2, leading=11, textColor=INK),
    "cap": ParagraphStyle("cap", fontName="Malgun", fontSize=8, leading=11, textColor=INK2, alignment=TA_CENTER, spaceBefore=6, spaceAfter=8),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=7.6, leading=10.5, textColor=INK),
    "bullet": ParagraphStyle("bullet", fontName="Malgun", fontSize=9.2, leading=14, textColor=INK, leftIndent=12, bulletIndent=2, spaceAfter=2),
}
WIDTH = A4[0] - 36 * mm


def P(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def table(rows, widths, header=True, align_right_from=1):
    data = [[P(str(c), "cellb" if (header and i == 0) else "cell") for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * WIDTH for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d6d5d0")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f0ec")))
    t.setStyle(TableStyle(style))
    return t


def figure(path, width_frac, caption):
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    width = WIDTH * width_frac
    return KeepTogether([Image(str(path), width=width, height=width * h / w), Spacer(1, 4), P(caption, "cap")])


def fig_architecture(path):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

    def box(x, y, w, h, title, detail, fill="#f4f8fd", edge=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fill, ec=edge, lw=1.2))
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=9.5, color=INK, weight="bold")
        ax.text(x + w / 2, y + h * 0.3, detail, ha="center", va="center", fontsize=7.6, color=INK2)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, color=INK2, lw=1))

    box(1, 20, 15, 12, "입력", "CSI 3.2초\n64×30링크×15", fill="#f1f0ec", edge=GRAY)
    box(20, 20, 15, 12, "링크 인코더", "링크별 MLP\n+ 변화량 |Δx|")
    box(39, 20, 15, 12, "시간 TCN", "인과적 합성곱 5층\n팽창 1·2·4·8·16")
    box(60, 30, 18, 11, "스켈레톤 헤드", "13관절 × (x, y)")
    box(60, 10, 18, 12, "자세·움직임 특징", "몸통 기울기, 중심, 범위\n관절 속도, CSI 변화량", fill="#f1f0ec", edge=GRAY)
    box(82, 10, 17, 12, "행동 헤드", "6개 행동 확률")
    box(82, 30, 17, 11, "출력 (20Hz)", "스켈레톤 + 행동\n+ 넘어짐 경보", fill="#f1f0ec", edge=GRAY)
    arrow(16, 26, 20, 26); arrow(35, 26, 39, 26)
    arrow(54, 29, 60, 35)                      # TCN -> skeleton head
    ax.plot([46.5, 46.5, 87], [20, 4, 4], color=INK2, lw=1)
    arrow(87, 4, 87, 10)                       # TCN -> activity head, routed below
    arrow(69, 30, 69, 22)                      # skeleton -> posture features
    arrow(78, 16, 82, 16)                      # posture features -> activity head
    arrow(78, 35.5, 82, 35.5)                  # skeleton -> output
    arrow(93, 22, 93, 30)                      # activity -> output
    ax.text(57, 44, "공통 인코더의 출력이 두 헤드로 갈라짐. 행동 헤드는 예측 스켈레톤의 자세 정보도 함께 받음", ha="center", fontsize=8, color=INK2)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_confusion(path):
    cm = np.array(STATS["val_confusion"], float)
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    labels = [ACT_KO[a] for a in ACT]
    ax.set_xticks(range(6)); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(range(6)); ax.set_yticklabels(labels)
    ax.set_xlabel("모델 예측"); ax.set_ylabel("실제 라벨")
    for i in range(6):
        for j in range(6):
            if cm[i, j] == 0:
                continue
            ink = "white" if norm[i, j] > 0.55 else INK
            ax.text(j, i, f"{norm[i, j] * 100:.0f}%\n({int(cm[i, j])})", ha="center", va="center", fontsize=7.5, color=ink)
    ax.set_xticks(np.arange(-.5, 6, 1), minor=True); ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_activity_error(path):
    val = STATS["val"]
    names = [a for a in ACT if a in val["by_activity"]]
    model = [val["by_activity"][a]["mpjpe_px"] for a in names]
    base = [val["baseline_mean_pose"][a]["mpjpe_px"] for a in names]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    y = np.arange(len(names))
    ax.barh(y - 0.19, base, height=0.34, color=GRAY, label="기준선: 평균 자세만 출력")
    ax.barh(y + 0.19, model, height=0.34, color=BLUE, label="모델 (CSI만 사용)")
    for i, (m, b) in enumerate(zip(model, base)):
        ax.text(m + 3, i + 0.19, f"{m:.0f}", va="center", fontsize=8, color=INK)
        ax.text(b + 3, i - 0.19, f"{b:.0f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([ACT_KO[a] for a in names]); ax.invert_yaxis()
    ax.set_xlabel("평균 관절 오차 (px, 낮을수록 좋음)")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_test_frames(path, log_path, video_path):
    log = json.load(open(log_path))
    acts = np.array([r["activity"] for r in log])
    alarm = np.array([r["alarm"] for r in log])
    picks = []
    for a in ("stand", "walk", "slow_lie", "lie"):
        idx = np.where(acts == a)[0]
        picks.append(int(idx[len(idx) // 2]))
    on = np.where(alarm & ~np.r_[False, alarm[:-1]])[0]
    picks += [int(on[0]) + 4, int(on[1]) + 4] if len(on) > 1 else []
    cap = cv2.VideoCapture(str(video_path))
    tiles = []
    for i in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        if ok:
            cv2.putText(img, f"{i / 20:.1f}s", (840, 525), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(cv2.resize(img, (640, 360)))
    while len(tiles) % 3:
        tiles.append(np.full_like(tiles[0], 255))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))


def f1_row(v):
    return f"{v['recall']:.3f}", f"{v['precision']:.3f}", f"{v['f1']:.3f}"


def build(run, log_path, video_path, out_pdf):
    tag = run.split("_")[0]
    fig_architecture(REPORT / "fig_architecture.png")
    fig_confusion(REPORT / f"fig_confusion_{tag}.png")
    fig_activity_error(REPORT / f"fig_activity_error_{tag}.png")
    fig_test_frames(REPORT / f"fig_test_frames_{tag}.jpg", log_path, video_path)

    sess, model, val, test = STATS["sessions"], STATS["model"], STATS["val"], STATS["test"]
    args, empty = model["args"], STATS.get("empty_room", {})
    cm = np.array(STATS["val_confusion"])
    I = {a: i for i, a in enumerate(ACT)}
    story = []

    # ---------------- summary
    story += [P(f"CSI 기반 스켈레톤 추정 및 행동 분류 모델 {tag}", "title"),
              P(f"데이터 구성, 혼동행렬, 결과 수치 · 학습 train 1~4 / 검증 train 5 / 테스트 test1 · 2026-11-04", "sub")]
    o = val["overall"]
    stress = {(r["model"], r["scale"]): r for r in STATS.get("drift_stress", {}).get("rows", [])}
    story += [P("1. 요약", "h1"),
              P("ESP32 노드 6대가 주고받는 Wi-Fi 채널 상태 정보(CSI)만 입력으로 받아, 사람의 2D 관절 13개 좌표와 행동 6가지를 "
                "초당 20회 동시에 출력하는 모델이다. 카메라 영상은 학습용 정답을 만들 때만 썼고, 추론에는 쓰지 않는다. "
                f"{tag}는 그날의 빈 방 CSI를 기준값으로 빼고(빈 방 보정), 학습 중에 녹화 간 실제 기본값 흔들림을 더해 "
                "날짜·환경이 바뀌어도 눕기·넘어지기를 놓치지 않도록 만든 버전이다.")]
    rows = [["항목", "결과", "비고"],
            ["검증(train 5) 관절 오차", f"{o['mpjpe_px']} px", f"평균 자세 기준선 {o['baseline_mpjpe_px']} px"],
            ["검증 행동 분류 macro-F1", f"{o['macro_f1']:.3f}", "6개 클래스, 프레임 단위"],
            ["검증 넘어짐 감지(사건 단위)", f"{val['fall_events']['detected']}/{val['fall_events']['events']}건, 오탐 {val['fall_events']['false_alarms']}건",
             f"평균 {val['fall_events']['mean_delay_s']}초 후 경보"],
            ["테스트(test1) 관절 오차", f"{test['assumed_camera']['all']['mpjpe_px']} px", f"평균 자세 기준선 {test['baseline_mean_pose']['all']['mpjpe_px']} px"]]
    if (tag, 3) in stress:
        rows.append(["기본값 3배 흔들림에서 누워있기 재현율", f"{stress[(tag, 3)]['lie']:.2f}", f"v3는 {stress[('v3', 3)]['lie']:.2f}"])
    rows.append(["파라미터 수", f"{model['params']:,}개", "추론 약 10~20 ms (노트북 CPU)"])
    story.append(table(rows, [0.36, 0.26, 0.38]))
    story.append(Spacer(1, 3))
    story.append(P("관절 오차는 1920×1080 기준 화면에서 예측 관절과 정답 관절 사이의 평균 거리(px)다. 화면 속 서 있는 사람의 키가 약 700 px이다.", "small"))

    # ---------------- data
    story += [P("2. 데이터", "h1"), P("2.1 수집 환경", "h2")]
    rec1 = sess["1"].get("recording", {})
    story += bullets([
        "ESP32 노드 6대가 같은 방에서 서로 신호를 주고받는다. 송수신 쌍 30개(6×5)에서 각각 초당 약 47회 CSI를 얻는다.",
        f"펌웨어 {rec1.get('firmware_folder', 'fw02')}, 와이파이 채널 {rec1.get('channel', 6)}, CSI 주기 50 Hz. 노트북이 UDP 5005번으로 받아 [PC 시각][길이][원본 패킷] 형식의 .bin으로 저장.",
        "CSI 한 프레임은 HT-LTF 서브캐리어 56개의 복소수 값과 RSSI. 모든 녹화는 2026-11-01 저녁, 같은 방에서 했다.",
    ])

    story.append(P("2.2 데이터 분할과 사용한 파일", "h2"))
    rows = [["세션", "용도", "녹화 시각", "CSI 파일 (길이)", "영상", "관절 정답", "행동 라벨"]]
    for k in ("1", "2", "3", "4", "5"):
        v = sess[k]; f = v["files"]; r = v.get("recording", {})
        when = (r.get("started") or "")[11:16]
        rows.append([f"train {k}", "학습" if v["split"] == "train" else "검증", when, f"{f['csi']} ({v['csi_seconds']:.0f}초)",
                     f["video"], f"YOLO + {f['mediapipe']}", f["labels"]])
    t1 = sess["test1"]
    rows.append(["test1", "테스트", (t1.get("recording", {}).get("started") or "")[11:16], f"{t1['files']['csi']} ({t1['csi_seconds']:.0f}초)",
                 "없음", f"{t1['files']['mediapipe']} (MediaPipe만)", "없음"])
    if empty:
        rows.append(["빈 방", "보정 기준", (empty.get("recording", {}).get("started") or "")[11:16], f"{empty['file']} ({empty['seconds']:.0f}초)",
                     "없음", "없음", "없음 (사람 없음)"])
    story.append(table(rows, [0.08, 0.08, 0.08, 0.27, 0.1, 0.21, 0.18]))
    story.append(Spacer(1, 4))

    story.append(P("2.3 데이터가 쓰인 곳", "h2"))
    story.append(table([
        ["데이터", "학습 (train 1~4)", "검증 (train 5)", "테스트 (test1)"],
        ["CSI", "모델 입력", "모델 입력", "모델 입력"],
        ["영상 → YOLO 관절", "스켈레톤 정답(주)", "스켈레톤 채점 기준(주)", "영상 없음"],
        ["MediaPipe 관절 (제공 파일)", "YOLO가 놓친 순간을 채움", "YOLO가 놓친 순간을 채움", "스켈레톤 채점 기준(유일), CSI와의 시간차 추정"],
        ["행동 라벨 CSV", "행동 정답, CSI·영상 시간 맞춤", "행동 채점, 혼동행렬, 시간 맞춤", "없음 (행동 정확도 측정 불가)"],
        ["빈 방 CSI (17_n6_empty)", "입력 보정 기준", "입력 보정 기준", "입력 보정 기준 (같은 날 녹화)"],
        ["모델 선택", "가중치 학습", "2 에폭마다 채점해 가장 좋은 에폭 선택", "선택 후 한 번 평가"],
    ], [0.22, 0.26, 0.26, 0.26]))
    story.append(Spacer(1, 3))
    story.append(P(f"선택된 에폭: {model['best_epoch']} / {args['epochs']}. 학습 중 흔들림 연습에는 train 1~3의 녹화 간 차이만 썼다.", "small"))

    story.append(P("2.4 행동 라벨", "h2"))
    story.append(P("라벨 CSV의 원래 13종 구간 라벨을 모델이 출력하는 6개 클래스로 묶었다. 수치는 CSI가 녹화된 구간 기준이다."))
    orig_order = ["stand", "walk", "two_steps", "return", "fall", "lie", "slow_lie", "lie_down", "getup", "adjust", "jump", "after_end"]
    rows = [["원래 라벨", "모델 클래스", "학습 구간 수", "학습 시간(초)", "검증 구간 수", "검증 시간(초)"]]
    for lab in orig_order:
        tr = [sess[str(s)]["labels_by_original"].get(lab, {"segments": 0, "seconds": 0}) for s in (1, 2, 3, 4)]
        va = sess["5"]["labels_by_original"].get(lab, {"segments": 0, "seconds": 0})
        cls = STATS["label_map"].get(lab, "other")
        rows.append([lab, f"{cls} ({ACT_KO[cls]})", sum(x["segments"] for x in tr), f"{sum(x['seconds'] for x in tr):.0f}", va["segments"], f"{va['seconds']:.0f}"])
    story.append(table(rows, [0.17, 0.25, 0.14, 0.15, 0.14, 0.15]))
    story.append(Spacer(1, 3))
    story.append(P("before_start(녹화 시작 전 대기)는 CSI가 없는 구간이라 제외했다. test1에는 행동 라벨이 없다.", "small"))
    rows = [["모델 클래스", "학습 시점 수 (20Hz)", "학습 비율", "검증 시점 수", "검증 비율"]]
    tr_tot = {a: sum(sess[str(s)]["frames_by_activity"][a] for s in (1, 2, 3, 4)) for a in ACT}
    va_tot = sess["5"]["frames_by_activity"]
    for a in ACT:
        rows.append([f"{a} ({ACT_KO[a]})", f"{tr_tot[a]:,}", f"{tr_tot[a] / sum(tr_tot.values()) * 100:.1f}%", f"{va_tot[a]:,}",
                     f"{va_tot[a] / sum(va_tot.values()) * 100:.1f}%"])
    rows.append(["합계", f"{sum(tr_tot.values()):,}", "100%", f"{sum(va_tot.values()):,}", "100%"])
    story.append(Spacer(1, 4))
    story.append(table(rows, [0.28, 0.2, 0.14, 0.2, 0.18]))
    story.append(Spacer(1, 3))
    story.append(P("넘어지기가 학습 시점의 1.6%뿐이라, 학습 때 넘어지기 구간을 6배, 천천히 눕기를 3배 더 자주 뽑았다.", "small"))

    story.append(P("2.5 정답 스켈레톤", "h2"))
    story += bullets([
        "train 1~5 영상에서 YOLO11s-pose로 관절을 뽑고(넘어짐·눕기 구간 초당 15장, 그 외 5장), YOLO가 놓친 순간은 제공된 MediaPipe 결과로 채웠다.",
        "관절 13개: " + ", ".join(JOINTS) + ".",
        "세션 4·5는 카메라가 약 100 px 옮겨져 있어 세션마다 화면 변환을 구해 세션 1 화면 좌표로 맞췄다.",
        "CSI와 영상 시간은 라벨 파일로 맞췄고, 움직임 상관으로 따로 구한 시간차가 라벨과 0.12초 이내로 일치했다. test1의 시간차(6.45초)는 같은 방법으로 추정했다.",
        "서있기 구간에서 믿을 값이 없거나 꺾인 다리(세션별 11~25%)는 곧은 다리 자세로 대체했다. 이 값은 학습에만 쓰고 채점에서 뺐다.",
    ])

    # ---------------- inputs / outputs / model
    story += [P("3. 입력과 출력", "h1")]
    story.append(table([
        ["항목", "내용"],
        ["입력 형태", f"{model['window']} 시점 × {model['links']} 링크 × {model['features_per_link']} 특징 (최근 3.2초, 20 Hz)"],
        ["링크별 특징", "서브캐리어 56개 진폭(프레임 평균으로 나눔)을 4개씩 묶은 14개 + RSSI 1개"],
        ["보정 (v5)", "그날 빈 방 2분의 평균 특징을 뺌. 학습·검증·test1은 학습한 날의 빈 방(17_n6_empty)을, 실시간은 당일 측정한 빈 방을 씀"],
        ["모델 내부 추가 입력", "직전 시점 대비 특징 변화량 |Δx| (움직임 크기)"],
        ["출력: 스켈레톤", "13개 관절 (x, y), 세션 1 카메라 화면 기준 픽셀(1920×1080)"],
        ["출력: 행동", "stand, walk, fall, lie, slow_lie, other 6개 확률"],
        ["넘어짐 경보", "fall 확률 0.7 초과가 0.4초 이어지면 경보 (모델 밖 후처리 규칙)"],
    ], [0.22, 0.78]))
    story += [P("4. 모델 구조와 학습", "h1"), figure(REPORT / "fig_architecture.png", 0.98, "그림 1. 모델 구조 (v3와 같음)")]
    story.append(table([
        ["구성 요소", "파라미터 수", "설명"],
        ["링크 인코더", f"{model['layers']['link_mlp']:,} + 링크 편향 {30 * 12}", "모든 링크가 공유하는 MLP(30→24→12) + 링크별 편향"],
        ["투영", f"{model['layers']['proj']:,}", "360 차원 → 128 차원"],
        ["시간 TCN", f"{model['layers']['tcn']:,}", "인과적 1D 합성곱 블록 5개(팽창 1, 2, 4, 8, 16), 과거 63 시점까지 봄"],
        ["스켈레톤 헤드", f"{model['layers']['pose']:,}", "128 → 128 → 26 (13관절 × x, y)"],
        ["행동 헤드", f"{model['layers']['activity']:,}", "128 + 자세·움직임 특징 11개 → 64 → 6"],
    ], [0.18, 0.2, 0.62]))
    story.append(Spacer(1, 4))
    story.append(P("학습 설정", "h2"))
    story.append(table([
        ["항목", "값", "항목", "값"],
        ["에폭", f"{args['epochs']} (선택: {model['best_epoch']})", "에폭당 스텝 × 배치", f"{args['steps_per_epoch']} × {args['batch']}"],
        ["학습률", f"{args['lr']} (OneCycle)", "가중치 감쇠 / 드롭아웃", f"{args['weight_decay']} / {args['dropout']}"],
        ["보정 방식", "빈 방 (norm=empty)", "흔들림 연습", f"실제 녹화 간 차이 × 최대 {args.get('drift_aug', 0)}배, 부호·크기 무작위"],
        ["입력 잡음 / 링크 끄기", f"{args['noise']} / {args['link_drop'] * 100:.0f}%", "손실", "관절 Smooth L1 + 행동 CE(0.3) + 걷기·눕기 혼동 벌점(1.0)"],
    ], [0.2, 0.28, 0.2, 0.32]))

    # ---------------- results
    story += [P("5. 결과", "h1"), P("5.1 검증 세트 (train 5): 행동 분류", "h2"),
              figure(REPORT / f"fig_confusion_{tag}.png", 0.72, "그림 2. 검증 세트 혼동행렬 (프레임 단위, 행 기준 비율과 프레임 수)")]
    rows = [["클래스", "재현율", "정밀도", "F1", "실제 프레임 수"]]
    for a in ACT:
        rows.append([f"{a} ({ACT_KO[a]})", *f1_row(val["activity"][a]), f"{cm[I[a]].sum():,}"])
    rows.append(["macro 평균", "", "", f"{o['macro_f1']:.3f}", f"{cm.sum():,}"])
    story.append(table(rows, [0.3, 0.17, 0.17, 0.16, 0.2]))
    story.append(Spacer(1, 4))
    off = cm.copy(); np.fill_diagonal(off, 0)
    worst = np.unravel_index(off.argmax(), off.shape)
    story += bullets([
        f"걷기 ↔ 누워있기 혼동: 누운 프레임 {cm[I['lie']].sum():,}개 중 walk {cm[I['lie'], I['walk']]}개, 걷는 프레임 {cm[I['walk']].sum():,}개 중 lie {cm[I['walk'], I['lie']]}개.",
        f"누워있기를 서있기로 판정: {cm[I['lie'], I['stand']]}개 ({cm[I['lie'], I['stand']] / cm[I['lie']].sum() * 100:.1f}%).",
        f"서있기를 걷기로 판정: {cm[I['stand'], I['walk']]}개 ({cm[I['stand'], I['walk']] / cm[I['stand']].sum() * 100:.1f}%). 이 때문에 걷기 정밀도가 "
        f"{val['activity']['walk']['precision']:.2f}로 낮다. 스켈레톤은 서 있는 자세로 맞게 나오고 행동 이름만 걷기로 바뀌는 경우다.",
        f"가장 큰 오류: {ACT_KO[ACT[worst[0]]]} → {ACT_KO[ACT[worst[1]]]} ({off[worst]}프레임). 기타에는 일어나기(getup)가 들어 있어 일어나 걷기 시작하는 순간과 섞인다.",
        f"넘어짐: 프레임 단위 재현율 {val['activity']['fall']['recall']:.2f}, 사건 단위 {val['fall_events']['detected']}/{val['fall_events']['events']}건 감지, 오탐 {val['fall_events']['false_alarms']}건.",
    ])

    story.append(P("5.2 검증 세트: 스켈레톤", "h2"))
    story.append(figure(REPORT / f"fig_activity_error_{tag}.png", 0.85, "그림 3. 행동별 평균 관절 오차와 평균 자세 기준선"))
    rows = [["행동", "관절 오차(px)", "PCK@50", "PCK@100", "기준선 오차(px)"]]
    for a in ACT:
        if a in val["by_activity"]:
            v, b = val["by_activity"][a], val["baseline_mean_pose"][a]
            rows.append([f"{a} ({ACT_KO[a]})", v["mpjpe_px"], f"{v['pck50']:.2f}", f"{v['pck100']:.2f}", b["mpjpe_px"]])
    rows.append(["전체", o["mpjpe_px"], f"{o['pck50']:.2f}", f"{o['pck100']:.2f}", o["baseline_mpjpe_px"]])
    story.append(table(rows, [0.3, 0.18, 0.15, 0.15, 0.22]))
    story.append(Spacer(1, 3))
    story.append(P("PCK@50 / PCK@100: 오차가 50 / 100 px 안에 드는 관절의 비율. 기준선은 학습 데이터의 평균 자세를 항상 출력하는 경우.", "small"))
    je = STATS["val_joint_error"]
    story.append(Spacer(1, 4))
    story.append(table([["관절"] + JOINTS[:7], ["오차(px)"] + je[:7], ["관절"] + JOINTS[7:] + [""], ["오차(px)"] + je[7:] + [""]],
                       [0.12] + [0.88 / 7] * 7, header=False))
    panels = REPORT / f"val_panels_{tag}.jpg"
    if panels.exists():
        story.append(figure(panels, 1.0, "그림 4. 검증 세트 실제 영상 위의 예측. 초록: CSI만으로 예측한 스켈레톤, 주황: 정답"))

    story.append(P("5.3 테스트 세트 (test1)", "h2"))
    a_cam, f_cam = test["assumed_camera"], test["fitted_scale_shift"]
    story.append(table([
        ["구간", "관절 오차(px)", "PCK@50", "PCK@100", "평가 관절 수"],
        ["전체", a_cam["all"]["mpjpe_px"], f"{a_cam['all']['pck50']:.2f}", f"{a_cam['all']['pck100']:.2f}", f"{a_cam['all']['joints']:,}"],
        ["서 있는 자세", a_cam["upright"]["mpjpe_px"], f"{a_cam['upright']['pck50']:.2f}", f"{a_cam['upright']['pck100']:.2f}", f"{a_cam['upright']['joints']:,}"],
        ["낮은 자세", a_cam["low"]["mpjpe_px"], f"{a_cam['low']['pck50']:.2f}", f"{a_cam['low']['pck100']:.2f}", f"{a_cam['low']['joints']:,}"],
        ["기준선 (평균 자세)", test["baseline_mean_pose"]["all"]["mpjpe_px"], f"{test['baseline_mean_pose']['all']['pck50']:.2f}",
         f"{test['baseline_mean_pose']['all']['pck100']:.2f}", ""],
        ["참고: 화면 배율·이동 1회 보정 후", f_cam["all"]["mpjpe_px"], f"{f_cam['all']['pck50']:.2f}", f"{f_cam['all']['pck100']:.2f}", ""],
    ], [0.34, 0.17, 0.15, 0.15, 0.19]))
    story.append(Spacer(1, 4))
    pc, share = test["posture_confusion"], test["predicted_activity_share"]
    story += bullets([
        "정답은 MediaPipe 관절뿐이고, 카메라 위치는 직전 녹화인 세션 5와 같다고 가정했다. 행동 라벨이 없어 행동 정확도와 혼동행렬은 낼 수 없다.",
        f"걷기·눕기 혼동: 모델 스켈레톤이 누운 {pc['own_lying_frames']:,} 프레임 중 walk {pc['walk_while_own_skeleton_lying'] * 100:.1f}%, 정답 몸통이 누운 {pc['lying_frames']:,} 프레임 중 walk {pc['walk_while_lying'] * 100:.1f}%.",
        "예측 행동 비율: " + ", ".join(f"{ACT_KO[a]} {share[a] * 100:.1f}%" for a in ACT) + ".",
        "넘어짐 경보 시각(영상): " + ", ".join(f"{s}초" for s in STATS["test_alarms_video_s"]) + " (맞는 경보인지는 라벨이 없어 확인 불가).",
    ])
    frames = REPORT / f"fig_test_frames_{tag}.jpg"
    story.append(figure(frames, 1.0, "그림 5. test1 재생 결과 (배경은 사람을 지운 방 사진, 스켈레톤과 행동은 CSI만으로 출력)"))

    story.append(P("5.4 버전 비교", "h2"))
    vb = STATS["val_by_version"]
    rows = [["검증 (train 5)", "v3 (서 있기 보정)", "v4 (빈 방 보정)", "v5 (빈 방 + 흔들림 연습)"]]
    keys = [("관절 오차(px)", lambda r: r["overall"]["mpjpe_px"]), ("macro-F1", lambda r: f"{r['overall']['macro_f1']:.3f}")]
    keys += [(f"{ACT_KO[a]} F1", (lambda a: lambda r: f"{r['activity'][a]['f1']:.3f}")(a)) for a in ("stand", "walk", "fall", "lie", "slow_lie")]
    keys += [("넘어짐 사건 감지 / 오탐", lambda r: f"{r['fall_events']['detected']}/{r['fall_events']['events']} / {r['fall_events']['false_alarms']}")]
    for name, fn in keys:
        rows.append([name] + [fn(vb[r]) for r in ("v3_posture", "v4_empty", "v5_drift")])
    story.append(table(rows, [0.28, 0.24, 0.24, 0.24]))
    story.append(Spacer(1, 3))
    story.append(P("v5는 관절 오차와 눕기·넘어지기 계열이 v3보다 좋고, 걷기 F1(서있기를 걷기로 판정하는 경우가 늘어남)은 v3보다 낮다. "
                   "v4가 관절 오차와 넘어지기 F1은 가장 좋지만, 기본값 흔들림에 약해(5.5) 실시간에는 v5를 쓴다.", "small"))
    story.append(Spacer(1, 6))
    rows = [["test1 관절 오차(px)", "학습 세션", "전체", "서 있는 자세", "낮은 자세"]]
    for k, v in STATS["test_comparison"].items():
        name, trained = k.split(" (")
        rows.append([name, trained.rstrip(")"), v["all"], v["upright"], v["low"]])
    story.append(table(rows, [0.2, 0.26, 0.18, 0.18, 0.18]))

    if stress:
        story.append(P("5.5 기본값 흔들림 시험 (다른 날 상황 재현)", "h2"))
        story.append(P("실시간 시연에서 v3가 눕기·넘어지기를 서있기·걷기로 판정한 증상을 재현하려고, 검증 세트에 같은 날 다른 녹화들 사이의 실제 "
                       "기본값 차이를 보정 이후에 더했다. 흔들림 벡터는 세션 4와 다른 세션 사이의 차이로, v5의 흔들림 연습(세션 1~3)에 쓰지 않은 것이다. "
                       "수치는 각 동작의 재현율(4개 벡터 평균)이다."))
        rows = [["흔들림", "모델", "서있기", "걷기", "누워있기", "천천히 눕기", "넘어지기", "누움→서있기", "누운 골반 높이"]]
        for scale in (1, 2, 3):
            for m in ("v3", "v4", "v5"):
                r = stress.get((m, scale))
                if r:
                    rows.append([f"×{scale}", m, f"{r['stand']:.2f}", f"{r['walk']:.2f}", f"{r['lie']:.2f}", f"{r['slow_lie']:.2f}",
                                 f"{r['fall']:.2f}", f"{r['lie_to_stand'] * 100:.0f}%", r["lying_hip_y"]])
        story.append(table(rows, [0.08, 0.07, 0.1, 0.1, 0.11, 0.12, 0.11, 0.14, 0.17]))
        story.append(Spacer(1, 3))
        story.append(P("누운 골반 높이는 화면 세로 좌표(px)로, 실제 누운 위치는 약 944, 서 있는 위치는 약 712다. 이 시험은 같은 날 녹화 간 차이를 키운 것이라, "
                       "다른 날의 실제 변화와 같다는 보장은 없다.", "small"))


    # ---------------- limits / usage
    story += [P("6. 한계와 해석 시 주의점", "h1")]
    story += bullets([
        "<b>단일 환경</b>: 학습·검증·테스트 데이터가 모두 같은 방, 같은 날(2026-11-01 저녁)에 녹화되었다. 다른 날 실시간 시연에서의 성능은 아직 수치로 검증하지 못했다.",
        "<b>정답의 한계</b>: 정답 스켈레톤은 YOLO·MediaPipe 추정값이다. 가려진 다리와 누운 자세에서 부정확하고, 서있기 다리 일부는 곧은 자세로 대체했다.",
        "<b>검증·테스트의 독립성</b>: train 5로 에폭을 골랐고, test1 점수는 이전 버전 설정을 고를 때 참고한 적이 있다. 넘어짐 경보 기준(0.7, 0.4초)은 train 1~5 결과로 정했다.",
        "<b>표본 수</b>: 넘어지기는 학습 18건, 검증 3건뿐이라 넘어짐 수치의 불확실성이 크다.",
        "<b>test1</b>: 행동 라벨과 영상이 없어 관절 정확도만 측정했다.",
        "<b>위치</b>: 학습 데이터의 눕기·넘어지기는 모두 같은 매트 위에서 일어났다. 다른 자리에서 눕는 경우는 학습되지 않았다.",
    ])
    story += [P("7. 실행 방법", "h1"), P("프로젝트 폴더(C:/Skeleton-Model)의 터미널에서 실행한다.")]
    cmds = [["실시간 (빈 방 파일 있음)", r".venv\Scripts\python.exe scripts\realtime.py --udp 5005 --empty-room EMPTY_RAW.bin"],
            ["실시간 (현장에서 빈 방 측정: E 키 → 30초 뒤 2분 측정, 음성 안내)", r".venv\Scripts\python.exe scripts\realtime.py --udp 5005"],
            ["서버로 복사 전송 추가", r"... --forward SERVER_IP:PORT"],
            ["재학습", r".venv\Scripts\python.exe scripts\train.py --train 1 2 3 4 --val 5 --name v5_drift --norm empty --empty-file data\csi\17_n6_empty_raw.bin --drift-aug 2.5 --drift-sessions 1 2 3 --motion-input --posture-head --confusion-weight 1.0 --epochs 20 --dropout 0.25 --noise 0.2 --link-drop 0.1"]]
    t = Table([[P("목적", "cellb"), P("명령", "cellb")]] + [[P(x, "cell"), P(y, "code")] for x, y in cmds], colWidths=[0.27 * WIDTH, 0.73 * WIDTH])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d6d5d0")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f0ec")),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(t)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Malgun", 7.5)
        canvas.setFillColor(colors.HexColor(INK2))
        canvas.drawString(18 * mm, 10 * mm, f"CSI 스켈레톤·행동 모델 {tag} 보고서")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out_pdf), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                            title=f"CSI 기반 스켈레톤 추정 및 행동 분류 모델 {tag}", author="")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(out_pdf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v5_drift")
    ap.add_argument("--test-log", default=str(OUT / "test1_skeleton_v5.json"))
    ap.add_argument("--test-video", default=str(OUT / "test1_skeleton_v5.mp4"))
    a = ap.parse_args()
    STATS.update(json.load(open(REPORT / f"stats_{a.run}.json", encoding="utf-8")))
    tag = a.run.split("_")[0]
    build(a.run, a.test_log, a.test_video, REPORT / f"CSI_Skeleton_Model_{tag}_Report.pdf")


if __name__ == "__main__":
    main()
