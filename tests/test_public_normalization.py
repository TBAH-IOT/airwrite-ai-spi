import numpy as np
from PIL import Image,ImageDraw

from airwrite.images import normalize_external


def test_small_public_glyph_is_upscaled_and_keeps_aspect():
    image=Image.new('L',(28,28),0)
    ImageDraw.Draw(image).rectangle((10,3,16,24),fill=255)
    result=normalize_external(image)
    assert result.size==(224,224)
    bbox=result.point(lambda p:255 if p>30 else 0).getbbox()
    width,height=bbox[2]-bbox[0],bbox[3]-bbox[1]
    assert 170<=height<=180 and width<height*.4
    assert result.getpixel((0,0))==0


def test_empty_public_image_stays_empty():
    result=normalize_external(Image.new('L',(28,28),0))
    assert result.getbbox() is None
