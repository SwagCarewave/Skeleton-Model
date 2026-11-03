"""Builds outputs/report/CSI_Skeleton_Model_Report.pdf from outputs/report/stats.json (run report_stats.py first)."""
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
from csipose.sessions import OUT

REPORT = OUT / "report"
STATS = json.load(open(REPORT / "stats.json", encoding="utf-8"))
ACT = STATS["activities"]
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


def fig_test_frames(path):
    log = json.load(open(OUT / "test1_skeleton.json"))
    acts = np.array([r["activity"] for r in log])
    alarm = np.array([r["alarm"] for r in log])
    picks = []
    for a in ("stand", "walk", "slow_lie", "lie"):
        idx = np.where(acts == a)[0]
        picks.append(int(idx[len(idx) // 2]))
    on = np.where(alarm & ~np.r_[False, alarm[:-1]])[0]
    picks += [int(on[0]) + 4, int(on[1]) + 4] if len(on) > 1 else []
    cap = cv2.VideoCapture(str(OUT / "test1_skeleton.mp4"))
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


def build():
    fig_architecture(REPORT / "fig_architecture.png")
    fig_confusion(REPORT / "fig_confusion.png")
    fig_activity_error(REPORT / "fig_activity_error.png")
    fig_test_frames(REPORT / "fig_test_frames.jpg")

    sess, model, val, test = STATS["sessions"], STATS["model"], STATS["val"], STATS["test"]
    args = model["args"]
    story = []

    # ---------------- cover / summary
    story += [P("CSI 기반 사람 스켈레톤 추정 및 행동 분류 모델", "title"),
              P("Wi-Fi CSI만으로 13개 관절 위치와 6가지 행동을 실시간(초당 20회)으로 추정 · 모델 버전 v3 · 2026-11-03", "sub")]
    story += [P("1. 요약", "h1"),
              P("ESP32 노드 6대가 서로 주고받는 Wi-Fi 신호의 채널 상태 정보(CSI)만 입력으로 받아, 사람의 2D 관절 13개 좌표와 "
                "행동(서있기·걷기·넘어지기·누워있기·천천히 눕기·기타)을 동시에 출력하는 모델을 만들었다. 카메라는 학습용 정답을 "
                "만들 때만 쓰고, 추론에는 쓰지 않는다. 최근 3.2초의 CSI만 사용하는 인과적 구조라서 실시간으로 동작한다.")]
    o = val["overall"]
    story.append(table([
        ["항목", "결과", "비고"],
        ["검증 세트 관절 오차", f"{o['mpjpe_px']} px", f"평균 자세 기준선 {o['baseline_mpjpe_px']} px"],
        ["검증 세트 행동 분류 macro-F1", f"{o['macro_f1']:.3f}", "6개 클래스, 프레임 단위"],
        ["검증 세트 넘어짐 감지", f"{val['fall_events']['detected']}/{val['fall_events']['events']}건, 오탐 {val['fall_events']['false_alarms']}건",
         f"평균 {val['fall_events']['mean_delay_s']}초 후 경보"],
        ["테스트 세트(test1) 관절 오차", f"{test['assumed_camera']['all']['mpjpe_px']} px", f"평균 자세 기준선 {test['baseline_mean_pose']['all']['mpjpe_px']} px"],
        ["걷기·눕기 혼동 (test1)", f"{test['posture_confusion']['walk_while_own_skeleton_lying'] * 100:.1f}%", "스켈레톤이 누운 프레임 중 '걷기'로 판정한 비율"],
        ["추론 시간 / 출력 지연", "약 10~15 ms / 약 0.12 초", "노트북 CPU, 초당 20회 출력"],
        ["파라미터 수", f"{model['params']:,}개", "약 1.6 MB"],
    ], [0.34, 0.26, 0.40]))
    story.append(Spacer(1, 4))
    story.append(P("관절 오차는 1920×1080 기준 화면에서 예측 관절과 정답 관절 사이의 평균 거리(px)다. 서 있는 사람의 키가 화면에서 약 700 px이므로 "
                   "40 px는 키의 약 6% 정도다.", "small"))

    # ---------------- data
    story += [P("2. 데이터", "h1"), P("2.1 수집 환경", "h2")]
    story += bullets([
        "ESP32 노드 6대가 같은 방에 배치되어 서로 신호를 주고받는다. 송신·수신 쌍이 30개(6×5)이며, 각 링크에서 초당 약 47회 CSI를 얻는다.",
        "펌웨어 fw02, 와이파이 채널 6, CSI 주기 50 Hz, 노트북이 UDP 5005번 포트로 수신하여 [PC 시각][길이][원본 패킷] 형식의 .bin으로 저장.",
        "각 CSI는 HT-LTF 서브캐리어 56개의 복소수 값과 RSSI를 담는다. 포맷은 녹화 파일에서 역분석했고, 이후 펌웨어 코드(csi_protocol_v3.h)와 대조했다.",
        "모든 데이터는 2026-11-01 저녁 약 1시간 반 동안 같은 방에서 녹화되었다.",
    ])
    story.append(P("2.2 데이터 분할", "h2"))
    rows = [["세션", "용도", "CSI 길이", "CSI 프레임", "20Hz 시점 수", "정답 출처"]]
    for k in ("1", "2", "3", "4", "5"):
        v = sess[k]
        rows.append([f"train {k}", {"train": "학습", "val": "검증"}[v["split"]], f"{v['csi_seconds']:.0f} 초", f"{v['csi_entries']:,}",
                     f"{v['frames_20hz']:,}", "비디오 → YOLO + MediaPipe, 행동 라벨 CSV"])
    t1 = sess["test1"]
    rows.append(["test1", "테스트", f"{t1['csi_seconds']:.0f} 초", f"{t1['csi_entries']:,}", f"{t1['frames_20hz']:,}", "MediaPipe 관절만 (비디오·행동 라벨 없음)"])
    story.append(table(rows, [0.10, 0.08, 0.11, 0.13, 0.13, 0.45]))
    story.append(Spacer(1, 4))
    story += bullets([
        "<b>학습</b>: train 1~4. 모델 가중치는 이 4개 세션으로만 학습했다.",
        "<b>검증</b>: train 5. 20 에폭 동안 2 에폭마다 채점하여 가장 좋은 에폭(18)을 골랐다. 가중치 학습에는 쓰지 않았다.",
        "<b>테스트</b>: test1 (23_test_01). 학습과 모델 선택이 끝난 뒤 평가했다. 행동 라벨이 없어 관절 정확도만 측정 가능하다.",
    ])

    story.append(P("2.3 행동 라벨", "h2"))
    story.append(P("라벨 CSV에는 원래 13종의 구간 라벨이 있다. 이를 모델이 출력하는 6개 클래스로 묶었다. 아래 수는 CSI가 녹화된 구간 기준이다."))
    orig_order = ["stand", "walk", "two_steps", "return", "fall", "lie", "slow_lie", "lie_down", "getup", "adjust", "jump", "after_end"]
    rows = [["원래 라벨", "모델 클래스", "학습 구간 수", "학습 시간(초)", "검증 구간 수", "검증 시간(초)"]]
    for lab in orig_order:
        tr = [sess[str(s)]["labels_by_original"].get(lab, {"segments": 0, "seconds": 0}) for s in (1, 2, 3, 4)]
        va = sess["5"]["labels_by_original"].get(lab, {"segments": 0, "seconds": 0})
        cls = STATS["label_map"].get(lab, "other")
        rows.append([lab, f"{cls} ({ACT_KO[cls]})", sum(x["segments"] for x in tr), f"{sum(x['seconds'] for x in tr):.0f}", va["segments"], f"{va['seconds']:.0f}"])
    story.append(table(rows, [0.17, 0.25, 0.14, 0.15, 0.14, 0.15]))
    story.append(Spacer(1, 3))
    story.append(P("before_start(녹화 시작 전 대기)는 CSI가 없는 구간이라 제외했다.", "small"))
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
    story.append(P("넘어지기는 학습 시점의 1.6%(약 31초)뿐이라, 학습 때 넘어지기 구간을 6배, 천천히 눕기를 3배 더 자주 뽑았다.", "small"))

    story.append(P("2.4 정답 스켈레톤 만들기", "h2"))
    story += bullets([
        "train 1~5 비디오에서 YOLO11s-pose로 관절을 추출했다(넘어짐·눕기 구간은 초당 15장, 그 외 5장). YOLO가 놓친 순간은 제공된 MediaPipe 결과로 채웠다. 신뢰도가 낮은 관절은 낮은 가중치로만 학습한다.",
        "관절 13개: " + ", ".join(JOINTS) + ". 눈·귀·손가락 등은 CSI로 구분하기 어려워 제외했다.",
        "세션 4·5는 카메라가 약 100 px 옮겨져 있어, 배경을 기준으로 세션마다 화면 변환을 구해 모두 세션 1 화면 좌표로 맞췄다.",
        "CSI와 영상의 시간은 라벨 파일 기준으로 맞췄다. 움직임 상관만으로 따로 구한 시간차가 라벨과 0.12초 이내로 일치하여 싱크를 검증했다. test1은 같은 방법으로 시간차(6.45초)를 추정했다.",
        "서있기 구간에서 믿을 만한 값이 없거나 꺾인 다리(세션별 11~25%)는 곧은 다리 자세로 대체했다. 이 값은 학습에만 쓰고 채점에서는 제외한다.",
    ])

    # ---------------- inputs / outputs
    story += [PageBreak(), P("3. 입력과 출력", "h1"), P("3.1 입력", "h2")]
    story.append(table([
        ["항목", "내용"],
        ["형태", f"{model['window']} 시점 × {model['links']} 링크 × {model['features_per_link']} 특징 (최근 3.2초, 20 Hz)"],
        ["링크별 특징 15개", "서브캐리어 56개의 진폭을 프레임 평균 진폭으로 나눈 값(자동 이득 변화 제거)을 4개씩 묶은 14개 + RSSI 1개"],
        ["시간 묶음", "0.05초마다 링크별로 들어온 CSI를 평균. 그 사이 패킷이 없으면 직전 값을 유지"],
        ["보정", "시작 후 처음 10초(사람이 서 있는 상태)의 평균을 빼서 날·환경 차이를 줄임"],
        ["모델 내부 추가 입력", "직전 시점 대비 특징 변화량 |Δx| (움직임 크기)"],
    ], [0.22, 0.78]))
    story.append(P("3.2 출력 (0.05초마다)", "h2"))
    story.append(table([
        ["출력", "내용"],
        ["스켈레톤", "13개 관절의 (x, y) 좌표, 세션 1 카메라 화면 기준 픽셀(1920×1080)"],
        ["행동", "6개 클래스 확률: stand, walk, fall, lie, slow_lie, other. 가장 높은 것을 표시"],
        ["넘어짐 경보", "fall 확률 0.7 초과가 0.4초(8 시점) 이어지면 경보. 이 규칙만 모델 바깥의 후처리"],
    ], [0.22, 0.78]))

    # ---------------- model
    story += [P("4. 모델 구조와 학습", "h1"),
              figure(REPORT / "fig_architecture.png", 0.98, "그림 1. 모델 구조")]
    story.append(table([
        ["구성 요소", "파라미터 수", "설명"],
        ["링크 인코더", f"{model['layers']['link_mlp']:,} + 링크 편향 {30 * 12}", "모든 링크가 공유하는 작은 MLP(30→24→12)와 링크마다 다른 학습 편향"],
        ["투영", f"{model['layers']['proj']:,}", "30개 링크 × 12 = 360 차원을 128 차원으로"],
        ["시간 TCN", f"{model['layers']['tcn']:,}", "인과적 1D 합성곱 블록 5개(팽창 1, 2, 4, 8, 16), 잔차 연결, GroupNorm. 과거 63 시점까지 봄"],
        ["스켈레톤 헤드", f"{model['layers']['pose']:,}", "128 → 128 → 26 (13관절 × x, y)"],
        ["행동 헤드", f"{model['layers']['activity']:,}", "128 + 자세 특징 11개 → 64 → 6"],
    ], [0.18, 0.2, 0.62]))
    story.append(Spacer(1, 4))
    story.append(P("행동 헤드가 받는 자세·움직임 특징 11개: 몸통(어깨 중심→골반 중심) 방향 2개, 몸통 길이 1개, 몸 중심 2개, 관절 범위(가로·세로) 2개, "
                   "관절 속도와 그 0.5초 평균 2개, CSI 변화량과 그 0.5초 평균 2개. 걷기와 가만히 누워 있기를 움직임 크기와 몸통 방향으로 구분하도록 넣었다. "
                   "스켈레톤 헤드가 행동 손실에 끌려가지 않도록, 이 특징은 역전파하지 않는다."))
    story.append(P("손실 함수", "h2"))
    story += bullets([
        "스켈레톤: 관절별 Smooth L1, 정답 신뢰도 × 클래스 가중치로 가중",
        f"행동: 클래스 가중 교차 엔트로피(가중치 {args['act_weight']})",
        f"걷기·눕기 혼동 벌점(가중치 {args['confusion_weight']}): 누운 구간의 walk 확률 + 걷는 구간의 lie 확률",
        "각 3.2초 창의 마지막 12 시점에 대해 손실 계산",
    ])
    story.append(P("학습 설정", "h2"))
    story.append(table([
        ["항목", "값", "항목", "값"],
        ["에폭", f"{args['epochs']} (선택: {model['best_epoch']})", "에폭당 스텝", args["steps_per_epoch"]],
        ["배치", args["batch"], "학습률", f"{args['lr']} (OneCycle)"],
        ["가중치 감쇠", args["weight_decay"], "드롭아웃", args["dropout"]],
        ["입력 잡음", f"{args['noise']} (창마다 고정 성분 위주)", "링크 끄기", f"{args['link_drop'] * 100:.0f}% (패킷 손실 대비)"],
        ["하드웨어", "노트북 CPU 4스레드, GPU 없음", "학습 시간", "약 20분"],
    ], [0.18, 0.32, 0.18, 0.32]))

    # ---------------- results
    story += [P("5. 결과", "h1"), P("5.1 검증 세트 (train 5): 행동 분류", "h2")]
    story.append(figure(REPORT / "fig_confusion.png", 0.72, "그림 2. 검증 세트 혼동행렬 (프레임 단위, 행 기준 비율과 프레임 수)"))
    rows = [["클래스", "재현율", "정밀도", "F1", "실제 프레임 수"]]
    cm = np.array(STATS["val_confusion"])
    for i, a in enumerate(ACT):
        v = val["activity"][a]
        rows.append([f"{a} ({ACT_KO[a]})", f"{v['recall']:.3f}", f"{v['precision']:.3f}", f"{v['f1']:.3f}", f"{cm[i].sum():,}"])
    rows.append(["macro 평균", "", "", f"{val['overall']['macro_f1']:.3f}", f"{cm.sum():,}"])
    story.append(table(rows, [0.3, 0.17, 0.17, 0.16, 0.2]))
    story.append(Spacer(1, 4))
    story += bullets([
        "걷기 ↔ 누워있기 혼동은 0건이다(누운 프레임 1,701개 중 walk 0, 걷는 프레임 1,856개 중 lie 0).",
        "가장 큰 오류는 기타 → 걷기(364 프레임)다. 기타에는 일어나기(getup)가 들어 있는데, 일어나 걷기 시작하는 순간과 구분이 어렵다.",
        f"넘어짐은 프레임 단위 재현율이 0.70이지만, 사건 단위로는 3건 모두 감지했고 오탐은 0건이었다(평균 {val['fall_events']['mean_delay_s']}초 후 경보).",
    ])
    story.append(P("5.2 검증 세트: 스켈레톤", "h2"))
    story.append(figure(REPORT / "fig_activity_error.png", 0.85, "그림 3. 행동별 평균 관절 오차와 평균 자세 기준선"))
    rows = [["행동", "관절 오차(px)", "PCK@50", "PCK@100", "기준선 오차(px)"]]
    for a in ACT:
        if a in val["by_activity"]:
            v, b = val["by_activity"][a], val["baseline_mean_pose"][a]
            rows.append([f"{a} ({ACT_KO[a]})", v["mpjpe_px"], f"{v['pck50']:.2f}", f"{v['pck100']:.2f}", b["mpjpe_px"]])
    rows.append(["전체", val["overall"]["mpjpe_px"], f"{val['overall']['pck50']:.2f}", f"{val['overall']['pck100']:.2f}", val["overall"]["baseline_mpjpe_px"]])
    story.append(table(rows, [0.3, 0.18, 0.15, 0.15, 0.22]))
    story.append(Spacer(1, 3))
    story.append(P("PCK@50 / PCK@100: 오차가 50 px / 100 px 안에 드는 관절의 비율. 기준선은 학습 데이터의 평균 자세를 항상 출력하는 경우다.", "small"))
    je = STATS["val_joint_error"]
    story.append(Spacer(1, 4))
    story.append(table([["관절"] + JOINTS[:7], ["오차(px)"] + je[:7], ["관절"] + JOINTS[7:] + [""], ["오차(px)"] + je[7:] + [""]],
                       [0.12] + [0.88 / 7] * 7, header=False))
    story.append(figure(REPORT / "val_panels.jpg", 1.0, "그림 4. 검증 세트(학습에 쓰지 않은 train 5) 실제 영상 위의 예측. 초록: CSI만으로 예측한 스켈레톤, 주황: 정답"))

    story += [P("5.3 테스트 세트 (test1)", "h2")]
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
    pc = test["posture_confusion"]
    share = test["predicted_activity_share"]
    story += bullets([
        "test1의 정답은 MediaPipe 관절뿐이고, 카메라 위치는 바로 앞에 녹화한 세션 5와 같다고 가정했다. 시간차는 움직임 상관으로 추정했다(상관 최고점 0.44, 그 외 최고 0.08).",
        f"걷기·눕기 혼동: 모델 스켈레톤이 누운 {pc['own_lying_frames']:,} 프레임 중 walk 판정 {pc['walk_while_own_skeleton_lying'] * 100:.1f}%, "
        f"정답 몸통이 누운 {pc['lying_frames']:,} 프레임 중 walk 판정 {pc['walk_while_lying'] * 100:.1f}%.",
        "예측 행동 비율: " + ", ".join(f"{ACT_KO[a]} {share[a] * 100:.1f}%" for a in ACT) + ". 행동 라벨이 없어 정확도는 측정할 수 없다.",
        "넘어짐 경보: 영상 시각 " + ", ".join(f"{s}초" for s in STATS["test_alarms_video_s"]) + " (맞는 경보인지는 라벨이 없어 확인 불가).",
    ])
    story.append(P("모델 버전별 test1 관절 오차 (px)", "h2"))
    rows = [["버전", "학습 세션", "전체", "서 있는 자세", "낮은 자세", "변경점"]]
    notes = {"v1 (train 1-5)": "첫 모델", "v2 (train 1-5)": "서있기 다리 꺾임 수정", "v2 (train 1-4)": "v2와 같은 구조, 세션 1~4만",
             "v3 (train 1-4, val 5)": "움직임 입력 + 자세 정보 + 혼동 벌점, val로 에폭 선택"}
    for k, v in STATS["test_comparison"].items():
        name, trained = k.split(" (")
        rows.append([name, trained.rstrip(")"), v["all"], v["upright"], v["low"], notes.get(k, "")])
    story.append(table(rows, [0.08, 0.17, 0.1, 0.13, 0.12, 0.40]))
    story.append(Spacer(1, 6))
    story.append(figure(REPORT / "fig_test_frames.jpg", 1.0, "그림 5. test1 실시간 재생 결과 (배경은 사람을 지운 방 사진, 스켈레톤과 행동은 CSI만으로 출력)"))

    story.append(P("5.4 실시간 성능", "h2"))
    story.append(table([
        ["시험", "결과"],
        ["추론 시간", "평균 10~15 ms (노트북 CPU 2스레드). 0.05초 예산 안에 충분히 들어옴"],
        ["출력 지연", "패킷 도착부터 화면까지 약 0.12초 (늦게 오는 패킷을 0.1초 기다림)"],
        ["실시간 경로와 평가 경로 일치", "같은 데이터에서 관절 위치 차이 중앙값 1.5 px, 최대 22 px"],
        ["UDP 수신 / 서버로 복사 전송", "녹화 파일을 UDP로 재전송하여 시험. 초당 20회 출력, 서버가 꺼져 있어도 로컬 모델은 계속 동작"],
    ], [0.3, 0.7]))
    story.append(Spacer(1, 4))
    story.append(P("네트워크 지연·손실 시뮬레이션 (test1, 서버 경유 상황 가정)", "h2"))
    story.append(table([
        ["상황", "관절 오차(px)", "지연 없을 때와 차이(px)", "행동 판정 일치"],
        ["지연 없음 (녹화와 같음)", "54.2", "0", "100%"],
        ["지연 편차 약 30 ms, 손실 0.5%", "54.6", "5.2", "99.1%"],
        ["지연 편차 약 60 ms, 손실 1%", "54.9", "7.0", "98.4%"],
        ["지연 편차 약 100 ms, 손실 3%", "55.5", "8.5", "97.9%"],
        ["10초마다 1초 끊김", "58.4", "12.0", "96.5%"],
    ], [0.4, 0.18, 0.24, 0.18]))
    story.append(Spacer(1, 3))
    story.append(P("이 표의 '지연 없음' 오차는 처음 13초를 제외하고 계산해 5.3의 53.6 px와 약간 다르다.", "small"))

    # ---------------- limits
    story += [P("6. 한계와 해석 시 주의점", "h1")]
    story += bullets([
        "<b>단일 환경</b>: 모든 데이터가 같은 방, 같은 날 약 1시간 반 안에 녹화되었다. 다른 날, 다른 사람, 다른 방, ESP 위치 변경에 대한 성능은 확인되지 않았다.",
        "<b>정답의 한계</b>: 정답 스켈레톤은 YOLO·MediaPipe 추정값이며, 책상에 가려진 다리와 누운 자세에서 부정확하다. 서있기 다리 일부는 곧은 자세로 대체한 값이다.",
        "<b>검증·테스트의 독립성</b>: train 5로 에폭을 골랐으므로 검증 점수는 다소 낙관적일 수 있다. test1은 이전 버전들(v1·v2)의 설정을 고를 때 점수를 참고한 적이 있어 완전히 처음 보는 데이터는 아니다. 넘어짐 경보 기준(0.7, 0.4초)도 train 1~5의 결과를 보고 정했다.",
        "<b>넘어짐 표본 수</b>: 학습 18건, 검증 3건으로 적다. 이전 교차 평가에서는 세션에 따라 3건 중 1건만 감지한 경우도 있었다.",
        "<b>test1 행동 정확도 미측정</b>: test1에는 행동 라벨이 없다.",
        "<b>화면 좌표</b>: 출력은 세션 1 카메라 화면 기준 2D 좌표이며, 방 안의 실제 위치(미터)나 깊이를 직접 주지 않는다.",
        "<b>빈 방</b>: 사람이 없는 상태의 데이터가 없어, 빈 방에서의 출력은 의미가 없다.",
    ])
    story += [P("7. 실행 방법", "h1"), P("프로젝트 폴더(C:/Skeleton-Model)의 터미널에서 실행한다.")]
    cmds = [["실시간 (ESP → 노트북)", r".venv\Scripts\python.exe scripts\realtime.py --udp 5005"],
            ["실시간 + 서버로 복사 전송", r".venv\Scripts\python.exe scripts\realtime.py --udp 5005 --forward SERVER_IP:PORT"],
            ["녹화 파일 재생", r".venv\Scripts\python.exe scripts\realtime.py --replay data\csi\23_test_01_raw.bin"]]
    t = Table([[P("목적", "cellb"), P("명령", "cellb")]] + [[P(a, "cell"), P(b, "code")] for a, b in cmds] +
              [[P("재학습", "cell"), P("README.md의 '다시 학습하기' 참고", "cell")]], colWidths=[0.27 * WIDTH, 0.73 * WIDTH])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d6d5d0")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f0ec")),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(t)
    story.append(Spacer(1, 3))
    story.append(P("실시간 실행 시 수집 프로그램(csi_v2_receiver.py)은 꺼야 하며(같은 포트), 시작 후 10초는 사람이 서서 가만히 있어야 한다.", "small"))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Malgun", 7.5)
        canvas.setFillColor(colors.HexColor(INK2))
        canvas.drawString(18 * mm, 10 * mm, "CSI 스켈레톤·행동 모델 v3 보고서")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{doc.page}")
        canvas.restoreState()

    out = REPORT / "CSI_Skeleton_Model_Report.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                            title="CSI 기반 스켈레톤 추정 및 행동 분류 모델 v3", author="")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(out)


if __name__ == "__main__":
    build()
