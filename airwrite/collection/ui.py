from __future__ import annotations

import numpy as np

from ..images import render

TITLE = "Airwrite collector | review before save"


def build_panel(frame, recorder, label, writer, session, counts, mode, hand_status):
    import cv2
    panel = np.full((800,1280,3),(24,20,16),dtype=np.uint8)
    white,muted,accent = (238,239,244),(162,172,188),(94,220,160)

    def text(value,x,y,scale=.55,color=white,weight=1):
        cv2.putText(panel,str(value),(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,weight,cv2.LINE_AA)

    text("AIRWRITE / DATA COLLECTION",24,40,.8,accent,2)
    text(f"Writer: {writer}    Session: {session}    Mode: {mode.upper()}",24,72,.5,muted)
    text(f"LABEL  {label}",953,44,.85,accent,2)
    video = frame.copy()
    height,width = video.shape[:2]
    for stroke in recorder.strokes:
        if len(stroke) >= 2:
            xy = np.asarray([(int(x*height),int(y*height)) for x,y in stroke],dtype=np.int32)
            cv2.polylines(video,[xy],False,(80,240,150),2,cv2.LINE_AA)
    if recorder.latest and recorder.latest.point is not None:
        x,y = recorder.latest.point
        cv2.circle(video,(int(x*height),int(y*height)),7,(70,230,240),-1,cv2.LINE_AA)
    ratio = min(880/width,520/height)
    resized = cv2.resize(video,(max(1,int(width*ratio)),max(1,int(height*ratio))))
    ox,oy = 24+(880-resized.shape[1])//2,104+(520-resized.shape[0])//2
    panel[oy:oy+resized.shape[0],ox:ox+resized.shape[1]] = resized
    cv2.rectangle(panel,(24,104),(904,624),(60,66,76),1)
    text(hand_status,24,651,.55,accent if "found" in hand_status else muted)
    canvas = cv2.cvtColor(np.asarray(render(recorder.strokes)),cv2.COLOR_GRAY2BGR)
    canvas = cv2.resize(canvas,(280,280),interpolation=cv2.INTER_NEAREST)
    panel[104:384,952:1232] = canvas
    color = accent
    if recorder.state == "REVIEW" and not recorder.pending.quality_ok:
        color = (90,100,245)
    text(recorder.state,952,419,.75,color,2)
    if recorder.pending:
        q = recorder.pending.quality
        text(f"{q['point_count']} points / {q['stroke_count']} strokes",952,449,.45,muted)
        text("PASS" if recorder.pending.quality_ok else "RETRY REQUIRED",952,478,.6,color,2)
    text("SAVED IN THIS SESSION",952,521,.5,muted)
    for i,key in enumerate(("S","G","R","T","UNKNOWN")):
        text(f"{i+1}  {key:7s}  {counts.get(key,0):4d}",952,549+i*25,.5,
             accent if key == label else white)
    cv2.line(panel,(24,684),(1256,684),(60,66,76),1)
    text(recorder.message[:110],24,715,.53,color)
    if mode == "manual":
        text("SPACE  start / pen up / resume     ENTER  finish & review",24,747,.5,white)
    else:
        text("OPEN  ready     INDEX  draw     PINCH  pen up     FIST  finish",24,747,.5,white)
    text("Y  save review     R/C  discard     1-5  label when ready     ESC/Q  quit",24,778,.5,muted)
    return panel
