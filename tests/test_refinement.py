"""Geometric failure regressions independent of any one Pokémon identity."""
import cv2
import numpy as np
from tierlens.camera_geometry import detected_geometry, photo_geometry
from tierlens.card_detector import Detection
from tierlens.images import warp_card
from tierlens.pipeline import analyze


def test_outer_border_wins_over_large_inner_text_panel_and_preserves_resolution():
    image = np.full((2200,1800,3),210,np.uint8)
    points=np.float32([[260,230],[1520,280],[1470,2020],[220,1980]])
    card=np.full((1500,1050,3),90,np.uint8)
    cv2.rectangle(card,(55,750),(1000,1400),(180,130,190),-1)
    cv2.rectangle(card,(55,750),(1000,1400),(10,10,10),6)
    transform=cv2.getPerspectiveTransform(np.float32([[0,0],[1049,0],[1049,1499],[0,1499]]),points)
    warped=cv2.warpPerspective(card,transform,(1800,2200))
    mask=cv2.warpPerspective(np.full(card.shape[:2],255,np.uint8),transform,(1800,2200))
    image[mask>0]=warped[mask>0]
    geometry=detected_geometry(image,(215,225,1525,2025),.95)
    assert geometry['perspective_verified']
    assert geometry['high_resolution_card'].shape[0]>1600
    assert geometry['card'].shape[:2]==(880,630)
    # The top half must survive; choosing the attack panel loses the dark top.
    assert geometry['high_resolution_card'][:400].mean()<110


def test_no_edges_cannot_verify_yolo_rectangle():
    result=detected_geometry(np.full((1000,800,3),128,np.uint8),(100,100,700,900),.95)
    assert not result['perspective_verified']


def test_native_resolution_warp_does_not_upsample_small_capture():
    image=np.zeros((300,220,3),np.uint8)
    high=warp_card(image,np.float32([[10,10],[200,10],[200,290],[10,290]]),preserve_resolution=True)
    assert high.shape[0]<=280 and high.shape[1]<=190


def test_upload_routes_detected_card_through_refinement():
    class Detector:
        def detect(self,image,confidence):return [Detection((100,100,400,540),.9)]
    image=np.full((650,550,3),20,np.uint8)
    cv2.rectangle(image,(100,100),(400,540),(220,220,220),-1)
    geometry=photo_geometry(image,Detector())
    assert geometry['perspective_verified'] and geometry['detector']['confidence']==.9


def test_symbol_branch_receives_native_crop_and_reference_receives_small_copy(monkeypatch):
    native=np.full((1600,1145,3),150,np.uint8)
    small=np.full((880,630,3),150,np.uint8)
    def symbol(image):
        assert image is native
        return {'tier':'Rare'}
    class Index:
        def match(self,image,shortlist):
            assert image is small
            return None
    monkeypatch.setattr('tierlens.pipeline.analyze_symbols_auto',symbol)
    result=analyze(small,Index(),roi=None,geometry={'card':small,'high_resolution_card':native})
    assert result['tier']=='Rare'
