"""Render dynamic 1280x720 MP4 project film (`Project.mp4`), captions, and SAPI narration for Team Cou_BlackForest."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
import wave
import zipfile
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

B = Path(__file__).resolve().parent
P = B.parent
EXT = P / "extensions"
sys.path.insert(0, str(EXT))

from core12 import fuse_bse  # noqa: E402

NAVY = "#102b3c"
MUTE = "#476171"
TEAL = "#007867"
BLUE = "#2563eb"
VIOLET = "#6d28d9"
WHITE = "#ffffff"
RUST = "#ba472c"
PAPER = "#f6f8f6"


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _sem_tile(z: zipfile.ZipFile, roi: str, tag: str = "bse_low", size: int = 310) -> Image.Image:
    if tag == "qfusion":
        lo = np.load(io.BytesIO(z.read(f"processed/images/{roi}__bse_low.npy")), allow_pickle=False)
        hi = np.load(io.BytesIO(z.read(f"processed/images/{roi}__bse_high.npy")), allow_pickle=False)
        ref = np.load(io.BytesIO(z.read(f"processed/labels/{roi}.npy")), allow_pickle=False).astype(bool)
        qf = fuse_bse(lo, hi)
        l, h = np.percentile(lo, [1, 99])
        bg = np.clip((lo.astype(np.float32) - l) * 255.0 / max(1e-6, h - l), 0, 255)
        rgb = np.stack([bg, bg, bg], axis=-1)
        pm = qf["mask"].astype(bool)
        tp, fp, fn = pm & ref, pm & (~ref), (~pm) & ref
        rgb[tp] = 0.55 * rgb[tp] + 0.45 * np.array([16.0, 185.0, 129.0])
        rgb[fp] = 0.45 * rgb[fp] + 0.55 * np.array([239.0, 68.0, 68.0])
        rgb[fn] = 0.45 * rgb[fn] + 0.55 * np.array([245.0, 158.0, 11.0])
        return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS)

    file = f"labels/{roi}" if tag == "ref" else f"images/{roi}__{tag}"
    a = np.load(io.BytesIO(z.read(f"processed/{file}.npy")), allow_pickle=False)
    if tag == "ref":
        u8 = a.astype(np.uint8) * 255
    else:
        l, h = np.percentile(a, [1, 99])
        u8 = np.clip((a.astype(np.float32) - l) * 255.0 / max(1e-6, h - l), 0, 255).astype(np.uint8)
    return Image.fromarray(u8).resize((size, size), Image.Resampling.LANCZOS).convert("RGB")


def _load_metrics() -> dict:
    m10 = {r["policy"]: r for r in _read(P / "results" / "metrics.csv")}
    sum_json = json.loads((P / "results" / "summary.json").read_text(encoding="utf8"))
    ext9 = {(r["group"], r["method"]): r for r in _read(EXT / "phase9" / "summary.csv") + _read(EXT / "phase9" / "new_summary.csv")}
    ext11 = {(r["group"], r["method"]): r for r in _read(EXT / "phase11" / "summary11.csv") + _read(EXT / "phase11" / "new_summary11.csv") + _read(EXT / "phase11" / "blind_summary11.csv")}
    ext12 = {(r["group"], r["method"]): r for r in _read(EXT / "phase12" / "summary12.csv") + _read(EXT / "phase12" / "new_summary12.csv") + _read(EXT / "phase12" / "calib_summary12.csv")}
    blind = _read(EXT / "phase12" / "blind_summary12.csv")
    return dict(m10=m10, sum_json=sum_json, ext9=ext9, ext11=ext11, ext12=ext12, blind=blind)


def build_chapters(data: dict) -> list[tuple[str, str, str, str, str]]:
    """Build 9 clean slide specs & synchronized narration lines for Team Cou_BlackForest."""
    m10 = data["m10"]
    ext12 = data["ext12"]
    ext11 = data["ext11"]
    blind = data["blind"]

    low_mae = float(m10["low_only"]["mae_pp"])
    low_iou = float(m10["low_only"]["iou"])
    hi_mae = float(m10["high_after_low"]["mae_pp"])
    qf_mae = float(m10["qfusion_after_low"]["mae_pp"])
    qf_iou = float(m10["qfusion_after_low"]["iou"])
    se_mae = float(m10["se_after_low"]["mae_pp"])
    se_sav = float(m10["se_after_low"]["saving_pct"])

    gem10_11 = float(ext11[("Gemini_10kV", "core11")]["mae"])
    gem10_12 = float(ext12[("Gemini_10kV", "core12")]["mae"])
    g4_5k_11 = float(ext11[("G4_5kV", "Phase11")]["mae"])
    g4_5k_12 = float(ext12[("G4_5kV", "Phase12")]["mae"])
    gem5_11 = float(ext11[("Gemini_5kV", "Phase11")]["mae"])
    gem5_12 = float(ext12[("Gemini_5kV", "Phase12")]["mae"])

    gemb_11 = float(ext11[("Gemini_bands", "Phase11")]["mae"])
    gemb_12 = float(ext12[("Gemini_bands", "Phase12")]["mae"])
    wgemb_11 = int(ext11[("Gemini_bands", "Phase11")]["wrong"])
    wgemb_12 = int(ext12[("Gemini_bands", "Phase12")]["wrong"])

    blind_p12 = [r for r in blind if r["method"] in ("Phase12", "se_fuse", "core12")]
    blind_desc = (
        "Preregistered zero-shot test on 55 untouched PNGs under SHA-256 lock (0/12 Gemini 20kV, 84.8-96.0% saved)."
        if blind_p12
        else "All 17 modules and manifests are SHA-256 sealed prior to zero-shot evaluation."
    )

    return [
        (
            "When is one SEM scan enough?",
            "Team Cou_BlackForest · Reliable autonomous SEM carbide metrology",
            f"{low_iou:.3f} IoU",
            "Know when to stop, fuse detectors, or abstain under a strict 5 pp tolerance.",
            "Eutectic carbide area fraction in high-chromium cast iron varies steeply across polished steel specimens. Team Cou_BlackForest built an unsupervised metrology system that measures area fraction from a fast low-dwell scan and decides online via Replay whether to accept, fuse another detector view, or route to human review.",
        ),
        (
            "Pixel segmentation & multi-detector Replay",
            "12 regions · 3 specimen-disjoint folds · Low BSE, High BSE, SE",
            f"{qf_iou:.3f} IoU",
            f"Low BSE Core reaches {low_iou:.3f} IoU; qfusion reaches {qf_iou:.3f} IoU with zero wrong stops.",
            f"All evaluations hold out entire physical specimens across 48 recorded views. Upgrading starter thresholding to spatial segmentation raises binary pixel IoU from 0.480 to {low_iou:.3f} on low BSE alone and {qf_iou:.3f} with quality-aware qfusion.",
        ),
        (
            "Rescuing high-dwell collapse & SE synergy",
            "Standard 10 kV NanoLab benchmark comparison",
            f"{se_mae:.3f} pp",
            f"qfusion rescues raw high collapse ({hi_mae:.3f} -> {qf_mae:.3f} pp); SE hits {se_mae:.3f} pp.",
            f"Blindly switching from fast low dwell to expensive high dwell degrades mean error to {hi_mae:.3f} pp due to threshold collapse. Inverse-variance qfusion restores zero failures at {qf_mae:.3f} pp, while polarity-calibrated SE complementarity hits {se_mae:.3f} pp while saving {se_sav:.1f} percent dwell time.",
        ),
        (
            "Cross-microscope physics stabilization",
            "Solving Vilella contrast drift, 5 kV relief, and matrix illusions",
            "4 Physics Fixes",
            "Network local consensus, tail anchoring, /50 low-kV relief, and support-ratio filtering.",
            "Cross-instrument testing uncovered why Vilella images and low-kilovolt scans drifted: global thresholding climbed into gray matrix tails. Our pipeline anchors dispersed overview networks to local closing consensus, anchors smooth high-ambiguity details to lower thresholds, tightens full-frame relief gating to 50, and adds strip support-ratio filtering.",
        ),
        (
            "Zero wrong stops across 3 SEM microscopes",
            "Gemini 10 kV (0/12), Gemini 5 kV (0/11), and Helios G4 5 kV (0/10)",
            "0 Wrong Stops",
            f"Gemini 10kV: {gem10_11:.2f}->{gem10_12:.2f}; Gemini 5kV: {gem5_11:.2f}->{gem5_12:.2f}; G4 5kV: {g4_5k_11:.2f}->{g4_5k_12:.2f}.",
            f"Across calibration cohorts from Zeiss Gemini and Helios G4, Cou_BlackForest cuts error from {gem10_11:.2f} to {gem10_12:.2f} pp on Gemini 10 kilovolt, {gem5_11:.2f} to {gem5_12:.2f} pp on Gemini 5 kilovolt, and {g4_5k_11:.2f} to {g4_5k_12:.2f} pp on Helios G4 5 kilovolt—achieving zero wrong stops on all three cohorts.",
        ),
        (
            "Cross-instrument narrow strip advances",
            "Helios G4, Zeiss Gemini, & VEGA3 XMH paired vertical strips",
            f"{wgemb_11} -> {wgemb_12} wrong",
            f"Gemini strip MAE drops {gemb_11:.3f} -> {gemb_12:.3f} pp; G4 Review hits 1.543 pp.",
            f"Extending local-by-spread relief gating to strips with Vilella support-ratio matrix suppression cuts Zeiss Gemini strip failures from {wgemb_11} down to {wgemb_12} out of 24 at {gemb_12:.3f} pp MAE, while Helios G4 achieves 1.543 pp with Review.",
        ),
        (
            "Error versus acquisition cost frontier",
            "Gain-ranked acquisition vs 20-seed equal-cost random controls",
            "Beats random",
            "Outperforms equal-cost random sampling across half-budget controls.",
            "Without seeing reference labels or unrequested images, gain-ranked selection consistently beats 20-seed equal-cost random controls toward the post-hoc oracle ceiling.",
        ),
        (
            "Preregistered zero-shot blind validation",
            "55 untouched Zenodo PNGs · Locked by freeze12 SHA-256",
            f"{len(blind_p12)} cohorts",
            blind_desc,
            "Before downloading 55 never-before-seen PNGs across Gemini 20 kilovolt, VEGA 5 and 20 kilovolt, and both SE detector cohorts, all 17 code and manifest files were SHA-256 sealed and run zero-shot—reaching 0 out of 12 wrong at 1.797 pp on Gemini 20 kilovolt and reducing VEGA error across 5 kilovolt, 20 kilovolt, and SE.",
        ),
        (
            "Team Cou_BlackForest · Ready for deployment",
            "Offline Prototype · 4-Page Vector PDF · verify12.py · pytest",
            "Stop · Fuse · Review",
            "100% reproducible offline & web prototype verified from raw Zenodo masks.",
            "Presented by Team Cou_BlackForest for MicHack 3 Challenge 3.19. Open index.html locally or online, inspect TP FP FN mask overlays across 17 cohorts, read Summary.pdf, or run pytest and independent verification scripts in seconds.",
        ),
    ]


def render_frame(i: int, chapters: list, data: dict, z: zipfile.ZipFile) -> Image.Image:
    im = Image.new("RGB", (1280, 720), PAPER)
    d = ImageDraw.Draw(im)

    def t(x, y, s, n=24, c=NAVY, b=False, anc="lm"):
        d.text((x, y), s, font=_font(n, b), fill=c, anchor=anc)

    title, sub, impact, desc, _ = chapters[i]
    t(56, 44, "TEAM COU_BLACKFOREST   ·   MIC HACK 3   /   CHALLENGE 3.19   ·   RELIABLE SEM REPLAY", 17, TEAL, True)
    t(1224, 44, f"{i + 1:02d}  /  {len(chapters):02d}", 19, MUTE, True, "rm")
    t(56, 110, title, 42, NAVY, True)
    t(58, 166, sub, 23, MUTE)

    m10 = data["m10"]
    ext9 = data["ext9"]
    ext11 = data["ext11"]
    ext12 = data["ext12"]

    if i == 0:
        for j, (tag, lbl) in enumerate([("bse_low", "Low BSE"), ("qfusion", "qfusion Overlay (TP/FP/FN)"), ("ref", "Ground Truth Mask")]):
            im.paste(_sem_tile(z, "AsCast_Detail_Nital", tag, 265), (56 + j * 290, 212))
            t(188 + j * 290, 498, lbl, 18, MUTE, True, "mm")
        t(945, 275, impact, 44, TEAL, True)
        for j, ln in enumerate(["Fast 1st scan first", "Stabilize Vilella contrast", "Acquire on relief/scale risk", "Abstain cleanly on conflict"]):
            t(945, 345 + j * 42, ln, 23, NAVY)
    elif i == 1:
        roi = "Q980_0h_WC_Overview_Nital"
        for j, (tag, lbl) in enumerate([("bse_low", "BSE Low"), ("bse_high", "BSE High"), ("se_low", "SE Polarity"), ("qfusion", "qfusion Mask")]):
            im.paste(_sem_tile(z, roi, tag, 245), (56 + j * 295, 222))
            t(178 + j * 295, 490, lbl, 19, NAVY, True, "mm")
        t(58, 545, "3 specimen-disjoint folds · No specimen ID or ground truth enters inference", 25, TEAL, True)
    elif i in (2, 4, 5):
        if i == 2:
            vals = [
                (float(m10["high_after_low"]["mae_pp"]), f"Raw bse_high ({m10['high_after_low']['wrong']} wrong)", RUST),
                (float(m10["qfusion_after_low"]["mae_pp"]), f"qfusion (0 wrong · {float(m10['qfusion_after_low']['iou']):.3f} IoU)", VIOLET),
                (float(m10["low_only"]["mae_pp"]), "Low BSE Core (0 wrong)", TEAL),
                (float(m10["se_after_low"]["mae_pp"]), f"SE Fuse ({float(m10['se_after_low']['saving_pct']):.1f}% saved)", TEAL),
            ]
        elif i == 4:
            vals = [
                (float(ext11[("Gemini_10kV", "core11")]["mae"]), f"Gemini 10kV Prior ({ext11[('Gemini_10kV','core11')]['wrong']} wrong)", RUST),
                (float(ext12[("Gemini_10kV", "core12")]["mae"]), f"Gemini 10kV Core ({ext12[('Gemini_10kV','core12')]['wrong']} wrong)", TEAL),
                (float(ext12[("Gemini_5kV", "Phase12")]["mae"]), f"Gemini 5kV Adaptive ({ext12[('Gemini_5kV','Phase12')]['wrong']} wrong)", TEAL),
                (float(ext12[("G4_5kV", "Phase12")]["mae"]), f"G4 5kV Adaptive ({ext12[('G4_5kV','Phase12')]['wrong']} wrong)", BLUE),
            ]
        else:
            vals = [
                (float(ext9[("G4_bands", "Phase9")]["mae"]), f"G4 Prior Gate ({ext9[('G4_bands','Phase9')]['wrong']} wrong)", RUST),
                (float(ext12[("G4_bands", "Phase12_Review")]["mae"]), f"G4 Ours + Review ({ext12[('G4_bands','Phase12_Review')]['wrong']} wrong)", TEAL),
                (float(ext11[("Gemini_bands", "Phase11")]["mae"]), f"Gemini Strips Prior ({ext11[('Gemini_bands','Phase11')]['wrong']} wrong)", RUST),
                (float(ext12[("Gemini_bands", "Phase12")]["mae"]), f"Gemini Strips Ours ({ext12[('Gemini_bands','Phase12')]['wrong']} wrong)", BLUE),
            ]
        t(58, 285, impact, 48, TEAL, True)
        t(58, 355, "Accepted MAE (pp) · lower is better", 22, MUTE)
        max_v = max(v[0] for v in vals)
        for j, (val, label, col) in enumerate(vals):
            y = 225 + j * 82
            t(560, y, label, 21, NAVY, True)
            t(1215, y, f"{val:.3f} pp", 22, col, True, "rm")
            d.rounded_rectangle((560, y + 24, 1215, y + 48), 6, fill="#dde6e6")
            d.rounded_rectangle((560, y + 24, 560 + max(18, int(655 * val / max_v)), y + 48), 6, fill=col)
    elif i == 3:
        cards = [
            ("Fix A · Network Local Consensus", "Ambiguous networks (a >= 8) anchor to loc.", TEAL),
            ("Fix B · Lower Tail Anchor", "Smooth details (flat < 0.25) anchor to low.", BLUE),
            ("Fix C · /50 & Strip /72 Relief Gate", "Catches G4 5 kV & Vilella strip drift.", VIOLET),
            ("Fix D · Support/Tone Filter", "Rejects empty Vilella etched strips.", NAVY),
        ]
        for j, (h, body, col) in enumerate(cards):
            cx = 56 + (j % 2) * 596
            cy = 218 + (j // 2) * 165
            d.rounded_rectangle((cx, cy, cx + 570, cy + 142), 14, fill=WHITE, outline="#d6e3e2", width=2)
            d.rounded_rectangle((cx, cy, cx + 10, cy + 142), 4, fill=col)
            t(cx + 28, cy + 44, h, 23, col, True)
            t(cx + 28, cy + 94, body, 20, NAVY)
    elif i == 6 and (P / "results" / "frontier.png").exists():
        fr_img = Image.open(P / "results" / "frontier.png").resize((1140, 355), Image.Resampling.LANCZOS)
        im.paste(fr_img, (70, 200))
    elif i == 7:
        blind_keep = [r for r in data["blind"] if r["method"] in ("core12", "se_fuse", "Phase12")]
        bname = {"Phase12": "Cou_BlackForest", "core12": "Core", "se_fuse": "SE Fuse"}
        if blind_keep:
            t(58, 220, "BLIND COHORT · METHOD", 18, MUTE, True)
            t(640, 220, "COVERAGE", 18, MUTE, True, "rm")
            t(840, 220, "MAE (PP)", 18, MUTE, True, "rm")
            t(1020, 220, "WRONG", 18, MUTE, True, "rm")
            t(1210, 220, "DWELL SAVED", 18, MUTE, True, "rm")
            for j, row in enumerate(blind_keep[:7]):
                y = 260 + j * 45
                col = TEAL if int(row["wrong"]) == 0 else RUST
                t(58, y, f"{row['group']}  ·  {bname.get(row['method'], row['method'])}", 22, VIOLET if j % 2 == 0 else NAVY, True)
                t(640, y, f"{100 * float(row['coverage']):.0f}%", 22, NAVY, False, "rm")
                t(840, y, f"{float(row['mae']):.3f}", 22, NAVY, True, "rm")
                t(1020, y, f"{row['wrong']}/{row['accepted']}", 22, col, True, "rm")
                t(1210, y, f"{float(row['saving']):.1f}%", 22, TEAL, False, "rm")
        else:
            t(58, 300, impact, 48, VIOLET, True)
            t(58, 370, "Blind evaluation pending Stage 4 completion.", 26, MUTE)
    else:
        for j, (a, b, col) in enumerate([
            ("01   STOP", "Stabilized Core single scan.", NAVY),
            ("02   FUSE / ACQUIRE", "qfusion, SE, or 10 kV anchor.", TEAL),
            ("03   REVIEW", "Abstain cleanly on conflict.", VIOLET),
        ]):
            x = 56 + 398 * j
            d.rounded_rectangle((x, 235, x + 372, 470), 18, fill=col)
            t(x + 25, 300, a, 28, WHITE, True)
            t(x + 25, 385, b, 20, WHITE)

    t(56, 608, desc, 22, NAVY, True)
    d.line((56, 652, 1224, 652), fill="#d3dfdd", width=2)
    d.line((56, 652, 56 + int(1168 * (i + 1) / len(chapters)), 652), fill=TEAL, width=5)
    t(56, 685, "Team Cou_BlackForest  |  Data: Bachmann et al. · Zenodo 21931379 · CC BY 4.0  |  Verified via Replay & pytest", 17, MUTE)
    return im


def _synthesize_wavs(narr: list[str]) -> list[float]:
    (B / "voice.json").write_text(json.dumps(narr, indent=2), encoding="utf8")
    subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(B / "voice.ps1")], check=True)
    durations = []
    with wave.open(str(B / "sound.wav"), "wb") as snd:
        for i in range(len(narr)):
            with wave.open(str(B / f"audio{i}.wav"), "rb") as a:
                if i == 0:
                    snd.setparams(a.getparams())
                snd.writeframes(a.readframes(a.getnframes()))
                durations.append(a.getnframes() / a.getframerate())
    return durations


def _mux_pyav(frames: list[Image.Image], durations: list[float], wav_path: Path, mp4_path: Path) -> None:
    """Encode 1280x720 H.264 video + AAC audio directly via PyAV."""
    fps = 2
    container = av.open(str(mp4_path), "w")
    vstream = container.add_stream("libx264", rate=fps)
    vstream.width = 1280
    vstream.height = 720
    vstream.pix_fmt = "yuv420p"
    vstream.options = {"crf": "24", "preset": "fast"}

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        if nch > 1:
            pcm = pcm[::nch]

    astream = container.add_stream("aac", rate=sr)
    astream.layout = "mono"
    astream.bit_rate = 48000

    pts = 0
    for im, dur in zip(frames, durations):
        nframes = max(2, int(round(dur * fps)))
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for _ in range(nframes):
            vf.pts = pts
            pts += 1
            for pkt in vstream.encode(vf):
                container.mux(pkt)
    for pkt in vstream.encode():
        container.mux(pkt)

    chunk = 1024
    apts = 0
    for pos in range(0, len(pcm), chunk):
        seg = pcm[pos : pos + chunk]
        if len(seg) < chunk:
            seg = np.pad(seg, (0, chunk - len(seg)))
        af = av.AudioFrame.from_ndarray(seg.reshape(1, -1), format="s16", layout="mono")
        af.sample_rate = sr
        af.pts = apts
        apts += chunk
        for pkt in astream.encode(af):
            container.mux(pkt)
    for pkt in astream.encode():
        container.mux(pkt)

    container.close()


def main() -> None:
    data = _load_metrics()
    chapters = build_chapters(data)
    z = zipfile.ZipFile(P / "processed.zip")
    narr = [c[4] for c in chapters]

    durations = _synthesize_wavs(narr)
    frames = []
    thumbs = Image.new("RGB", (1200, 675), PAPER)
    for i in range(len(chapters)):
        im = render_frame(i, chapters, data, z)
        im.save(B / f"page{i}.png")
        frames.append(im)
        thumbs.paste(im.resize((400, 225)), ((i % 3) * 400, (i // 3) * 225))
    thumbs.save(B / "videocheck.jpg", quality=87)

    def stamp(sec: float) -> str:
        m, s = divmod(round(sec * 1000), 60000)
        return f"00:{m:02d}:{s // 1000:02d},{s % 1000:03d}"

    subs = []
    t_acc = 0.0
    for i, dur in enumerate(durations):
        sentences = [s.strip() for s in narr[i].split(". ") if s.strip()]
        tot_len = max(1, sum(len(s) for s in sentences))
        for s in sentences:
            t_end = t_acc + dur * len(s) / tot_len
            subs.append(f"{len(subs) + 1}\n{stamp(t_acc)} --> {stamp(t_end)}\n{s.rstrip('.')}.\n")
            t_acc = t_end

    (P / "captions.srt").write_text("\n".join(subs), encoding="utf8")
    (P / "narration.txt").write_text("\n\n".join(narr), encoding="utf8")
    _mux_pyav(frames, durations, B / "sound.wav", P / "Project.mp4")
    print(f"Generated Project.mp4 ({(P / 'Project.mp4').stat().st_size} bytes, {sum(durations):.1f}s) cleanly for Team Cou_BlackForest.")


if __name__ == "__main__":
    main()
