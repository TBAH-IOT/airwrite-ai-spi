"""Gesture-only writing, review navigation and optional independent truth entry."""
from __future__ import annotations

import math
from dataclasses import replace

from .data import CLASSES

DEFAULTS={'reset_hold_ms':400,'start_hold_ms':350,'resume_hold_ms':120,
          'finish_hold_ms':600,'cancel_hold_ms':700,'next_hold_ms':800,
          'review_min_ms':1200,'feedback_hold_ms':1000,'max_frame_gap_ms':250,
          'direct_start_hold_ms':650,'start_radius':.04,'pose_grace_ms':180,
          'tracking_bridge_ms':240,'tracking_bridge_distance':.10,'control_grace_ms':180}


class HandsFreeControls:
    def __init__(self,config=None):
        self.c={**DEFAULTS,**(config or {})}
        if any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0
               for v in self.c.values()):raise ValueError('Invalid hands-free gesture timing')
        self.reset()

    def reset(self):
        self.armed=False
        self.key=None
        self.since=None
        self.last=None
        self.previous_state='READY'
        self.review_id=None
        self.review_at=None
        self.feedback_event=None
        self.feedback_latch=None
        self.gesture='MISSING'
        self.progress=0.
        self.hover_label=None
        self.event=None
        self.input_gesture='MISSING'
        self.last_draw_at=None
        self.last_control=None
        self.last_control_at=None
        self.start_anchor=None
        self.start_samples=0
        self.ink_active=False
        self.frame_gap_ms=None
        self.cadence_ok=True
        self.hint='Giơ riêng ngón trỏ và giữ yên 0,65 giây để bắt đầu viết.'

    def _hold(self,key,now,duration):
        if key!=self.key or self.since is None:self.key,self.since=key,now
        self.progress=min(1.,max(0.,(now-self.since)*1000/duration))
        return (now-self.since)*1000>=duration

    def consume_feedback(self):
        event=self.feedback_event
        self.feedback_event=None
        return event

    def status(self):
        return {'gesture':self.gesture,'armed':self.armed,'progress':self.progress,
                'input_gesture':self.input_gesture,'ink_active':self.ink_active,
                'frame_gap_ms':self.frame_gap_ms,'cadence_ok':self.cadence_ok,
                'hover_label':self.hover_label,'hint':self.hint,
                'feedback_zone':{'y0':.78,'y1':.98,'labels':CLASSES},'event':self.event}

    def observe(self,r,obs):
        self.event=None;self.progress=0.;self.hover_label=None
        previous=self.last
        self.frame_gap_ms=(obs.now-previous.now)*1000 if previous is not None else None
        self.cadence_ok=self.frame_gap_ms is None or 0<=self.frame_gap_ms<=self.c['max_frame_gap_ms']
        ordered=(previous is None or (obs.frame_id>previous.frame_id and obs.now>=previous.now))
        usable=(r._usable(obs) and ordered and (r.state!='REVIEW' or
            (obs.target_id==r.pending.target_id and obs.frame_size==r.pending.frame_size)))
        continuous=(previous is not None and usable and r._usable(previous) and
            0<=(obs.now-previous.now)*1000<=self.c['max_frame_gap_ms'] and
            previous.target_id==obs.target_id and previous.frame_size==obs.frame_size)
        if not continuous:
            self.key=self.since=None
            self.feedback_latch=None
            self.armed=False
            self.last_draw_at=None
            self.last_control=self.last_control_at=None
        if self.previous_state in ('DRAWING','PEN_UP') and r.state=='READY':
            self.armed=False;self.key=self.since=None
        self.last=obs
        self.input_gesture=obs.gesture if usable else 'MISSING'
        self.gesture=self.input_gesture
        before=r.state
        if usable and self.input_gesture in ('OPEN','FINISH','CANCEL'):
            self.last_control,self.last_control_at=self.input_gesture,obs.now
        elif self.input_gesture!='OTHER':self.last_control=self.last_control_at=None
        if usable and self.input_gesture=='DRAW':self.last_draw_at=obs.now
        uncertain_draw=(usable and self.input_gesture=='OTHER' and self.last_draw_at is not None and
            (obs.now-self.last_draw_at)*1000<=self.c['pose_grace_ms'] and before in ('READY','DRAWING'))
        if uncertain_draw:self.gesture='DRAW'
        control_grace=(usable and self.input_gesture=='OTHER' and self.last_control_at is not None and
            (obs.now-self.last_control_at)*1000<=self.c['control_grace_ms'] and
            ((before=='REVIEW' and self.last_control in ('OPEN','CANCEL')) or
             (before in ('DRAWING','PEN_UP') and self.last_control in ('FINISH','CANCEL')) or
             (before=='READY' and self.last_control=='OPEN')))
        if control_grace:self.gesture=self.last_control
        self.ink_active=False
        # An uncertain pose does not draw. Brief uncertainty preserves the anchor;
        # explicit pen-up/finish/cancel always breaks it immediately.
        observation=replace(obs,ink=False) if uncertain_draw else obs
        if before in ('DRAWING','PEN_UP'):
            if self.gesture not in ('DRAW','MISSING'):r.pen_up()
            elif before=='PEN_UP':
                if self.gesture=='DRAW' and self._hold('resume',obs.now,self.c['resume_hold_ms']):r.pen_down()
        r.observe(observation)
        if not usable:
            self.hint='Đưa tay phải rõ hơn vào khung. Nét đang viết sẽ hủy nếu mất tay quá lâu.'
            self.previous_state=r.state
            return
        if before in ('DRAWING','PEN_UP') and r.state=='READY':
            self.armed=False;self.key=self.since=None
            self.hint='Nét đã hủy. Giữ yên ngón trỏ 0,65 giây để bắt đầu lại.'
            self.previous_state=r.state
            return
        g=self.gesture
        if r.state=='READY':
            if g=='DRAW':
                duration=self.c['start_hold_ms'] if self.armed else self.c['direct_start_hold_ms']
                if (self.key!='start' or self.start_anchor is None or
                    math.dist(obs.point,self.start_anchor)>self.c['start_radius']):
                    self.key='start';self.since=obs.now;self.start_anchor=obs.point;self.start_samples=0
                if self.input_gesture=='DRAW':self.start_samples+=1
                self.hint=f'Giữ yên ngón trỏ {duration/1000:g} giây ở đầu nét để bắt đầu…'
                held=self._hold('start',obs.now,duration)
                if held and self.input_gesture=='DRAW' and self.start_samples>=3 and r.start(obs.now):
                    self.armed=False;self.key=self.since=None;self.event='started'
                    self.hint='Đang ghi nét. Di chuyển ngón trỏ để viết.'
            elif g=='OPEN':
                self.start_anchor=None
                if not self.armed:
                    self.hint='Mở tay để chuẩn bị nhanh, hoặc giữ yên ngón trỏ để bắt đầu trực tiếp.'
                    if self._hold('arm',obs.now,self.c['reset_hold_ms']) and self.input_gesture=='OPEN':
                        self.armed=True;self.key=self.since=None
                        self.hint='Đã sẵn sàng. Giơ riêng ngón trỏ và giữ ở đầu nét.'
                else:self.key=self.since=None
            else:
                self.key=self.since=None;self.start_anchor=None
                self.hint=('Chưa có chữ để hủy. Giữ yên ngón trỏ để bắt đầu.' if g=='CANCEL' else
                           'Giơ riêng ngón trỏ và giữ yên 0,65 giây để bắt đầu viết.')
        elif r.state in ('DRAWING','PEN_UP'):
            self.hint='Di chuyển ngón trỏ để viết. Chụm cái–trỏ nhấc bút; nắm tay kết thúc; dấu V hủy nét.'
            if uncertain_draw:self.hint='Cử chỉ chập chờn rất ngắn; đang giữ nét, chờ thấy rõ ngón trỏ.'
            if g=='FINISH':
                self.hint='Giữ nắm tay để kết thúc và nhận dạng…'
                if self._hold('finish',obs.now,self.c['finish_hold_ms']) and self.input_gesture=='FINISH':
                    if r.finish(obs.now) is not None:
                        self.review_id=r.pending.sample_id;self.review_at=obs.now
                        self.key=self.since=None;self.feedback_latch=None;self.event='finished'
            elif g=='CANCEL':
                self.hint='Giữ dấu V để hủy nét…'
                if self._hold('cancel',obs.now,self.c['cancel_hold_ms']) and self.input_gesture=='CANCEL':
                    r.cancel();self.armed=False;self.key=self.since=None;self.event='cancelled'
                    self.last_draw_at=None
                    self.hint='Đã hủy nét. Giữ yên ngón trỏ để viết lại.'
            elif g=='OPEN':
                self.key=self.since=None
                self.hint='Đã nhấc bút. Giơ trỏ để vẽ tiếp; nắm tay để nhận dạng chữ.'
            elif g!='DRAW':self.key=self.since=None
        elif r.state=='REVIEW':
            if self.review_id!=r.pending.sample_id:
                self.review_id=r.pending.sample_id;self.review_at=obs.now
                self.key=self.since=None;self.feedback_latch=None
            self.hint='Mở tay 0,8 giây: chữ tiếp. Dấu V 0,7 giây: bỏ chữ đang xem. Trỏ vào ô để xác nhận nhãn.'
            if g=='CANCEL':
                self.hint='Giữ dấu V 0,7 giây để bỏ chữ đang xem và viết lại…'
                if self._hold('cancel_review',obs.now,self.c['cancel_hold_ms']) and self.input_gesture=='CANCEL':
                    r.cancel();self.armed=False;self.review_id=self.review_at=None
                    self.key=self.since=None;self.feedback_event=self.feedback_latch=None
                    self.start_anchor=None;self.last_draw_at=None;self.event='cancelled_review'
                    self.last_control=self.last_control_at=None
                    self.hint='Đã bỏ chữ đang xem. Giữ yên ngón trỏ để viết lại.'
            elif g=='OPEN':
                self.feedback_latch=None
                self.hint='Giữ mở bàn tay 0,8 giây để sang chữ tiếp…'
                if self._hold('next',obs.now,self.c['next_hold_ms']) and self.input_gesture=='OPEN':
                    r.cancel();self.armed=True;self.review_id=self.review_at=None
                    self.key=self.since=None;self.event='next'
                    self.last_draw_at=None
                    self.hint='Sẵn sàng chữ mới. Giơ riêng ngón trỏ ở đầu nét.'
            elif (obs.now-self.review_at)*1000<self.c['review_min_ms']:
                self.key=self.since=None
                self.hint='Đã nhận dạng. Mở tay để viết chữ tiếp hoặc giữ dấu V để bỏ chữ đang xem.'
            elif g=='DRAW' and .78<=obs.point[1]<=.98:
                x=obs.point[0]/(obs.frame_size[0]/obs.frame_size[1])
                label=CLASSES[min(len(CLASSES)-1,int(x*len(CLASSES)))]
                self.hover_label=label
                if self._hold(('truth',label),obs.now,self.c['feedback_hold_ms']):
                    if self.feedback_latch!=label:
                        self.feedback_event=label;self.feedback_latch=label;self.event='feedback'
                    self.hint=f'Đã xác nhận nhãn {label}. Mở tay để viết chữ tiếp.'
            else:
                self.key=self.since=None;self.feedback_latch=None
        self.ink_active=(r.state=='DRAWING' and usable and observation.ink and self.input_gesture=='DRAW')
        if not self.cadence_ok:
            self.hint='Camera đang gửi hình chậm hoặc vừa gián đoạn. Mở tab camera ở phía trước rồi giữ cử chỉ lại.'
        self.previous_state=r.state
